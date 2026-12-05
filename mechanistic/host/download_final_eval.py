#!/usr/bin/env python3
"""Stream and verify one packed Colab evaluation checkpoint into a host directory."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
import time
from urllib.parse import quote


RECEIPT = "final-eval-archive.json"
VERIFICATION = "final-eval-download.json"
MIN_RESERVE = 4 * 1024**3
RECEIPT_LIMIT = 1024 * 1024
CHUNK = 1024 * 1024
HASH = re.compile(r"[0-9a-f]{64}")
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
TYPES = {
    "full": ("final-eval.delta.gz", "MOPD-checkpoint-delta-v1+gzip", "student_sha256"),
    "lora": ("final-eval.tar.gz", "tar+gzip", "adapter_sha256"),
}


class BackupError(Exception):
    pass


class TransferError(BackupError):
    pass


def require(condition, message, error=BackupError):
    if not condition:
        raise error(message)


def valid_digest(value):
    return isinstance(value, str) and HASH.fullmatch(value) is not None


def valid_file_map(files):
    return isinstance(files, dict) and bool(files) and all(
        isinstance(name, str) and SAFE_NAME.fullmatch(name)
        and isinstance(spec, dict) and type(spec.get("bytes")) is int and spec["bytes"] >= 0
        and valid_digest(spec.get("sha256"))
        for name, spec in files.items()
    )


def parse_receipt(data):
    try:
        receipt = json.loads(data)
    except (ValueError, UnicodeDecodeError) as exc:
        raise BackupError("Pack receipt is not valid JSON") from exc
    require(isinstance(receipt, dict) and type(receipt.get("format")) is int
            and receipt["format"] == 1, "Invalid pack receipt format")
    kind = receipt.get("parameterization")
    require(isinstance(kind, str) and kind in TYPES, "Invalid pack receipt parameterization")
    name, codec, key = TYPES[kind]
    require(receipt.get("purpose") == "weights-only evaluation backup"
            and receipt.get("codec") == codec and receipt.get("exact_resume_supported") is False
            and isinstance(receipt.get("run_id"), str) and bool(receipt["run_id"]),
            "Receipt does not describe a completed evaluation pack")
    archive = receipt.get("archive")
    require(isinstance(archive, dict) and archive.get("name") == name
            and type(archive.get("bytes")) is int and archive["bytes"] > 0
            and valid_digest(archive.get("sha256")), "Invalid archive identity in pack receipt")
    base = receipt.get("base")
    require(isinstance(base, dict) and isinstance(base.get("repo_id"), str) and bool(base["repo_id"])
            and isinstance(base.get("revision"), str) and bool(base["revision"])
            and valid_digest(base.get("model_lock_sha256")) and valid_file_map(base.get("files")),
            "Pack receipt is missing the pinned source base identity")
    reconstructed = receipt.get("reconstructed_files")
    require(valid_file_map(reconstructed) and "checkpoint_receipt.json" in reconstructed,
            "Pack receipt is missing checkpoint reconstruction evidence")
    identity = receipt.get("checkpoint_identity")
    require(isinstance(identity, dict) and valid_digest(identity.get(key))
            and type(identity.get("completed_rollout_batches")) is int and identity["completed_rollout_batches"] > 0,
            "Pack receipt has no verified completed checkpoint identity")
    return receipt


def check_space(path, needed):
    free = shutil.disk_usage(path).free
    required = MIN_RESERVE + needed
    require(free >= required, f"Insufficient host disk space: {free} bytes free; need {required} "
            "bytes including the 4 GiB reserve")


def hash_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class ColabFiles:
    def __init__(self, session):
        try:
            import requests
            from colab_cli.auth import AuthProvider
            from colab_cli.common import state
        except ImportError as exc:
            raise BackupError("Run with the Python interpreter from the installed google-colab-cli tool") from exc
        state.auth_provider = AuthProvider.ADC
        state.use_public_api = False
        self.runtime = state.get_session(session)
        self.http = requests.Session()
        self.request_exception = requests.RequestException

    def stream(self, remote, offset):
        url = self.runtime.url.rstrip("/") + "/files/" + quote(remote.strip("/"), safe="/")
        params = {"authuser": "0", "colab-runtime-proxy-token": self.runtime.token}
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            return self.http.get(url, params=params, headers=headers, stream=True,
                                 allow_redirects=False, timeout=(20, 60))
        except self.request_exception as exc:
            raise TransferError(f"Colab file request failed ({type(exc).__name__})") from None


def iter_binary(response):
    # Keep archive bytes unchanged, including archives whose filename ends in .gz.
    require(response.headers.get("Content-Encoding", "identity").lower() == "identity",
            "Unexpected HTTP content encoding", TransferError)
    try:
        yield from response.raw.stream(CHUNK, decode_content=False)
    except Exception as exc:
        # The low-level exception may include the credential-bearing request URL.
        raise TransferError(f"Colab file stream interrupted ({type(exc).__name__})") from None


def get_receipt(client, remote):
    for attempt in range(1, 4):
        try:
            with client.stream(remote, 0) as response:
                require(response.status_code != 404, "No committed final-eval pack receipt on the runtime")
                require(response.status_code == 200,
                        f"Pack receipt request returned HTTP {response.status_code}", TransferError)
                data = bytearray()
                length = response.headers.get("Content-Length")
                require(length is None or (length.isdecimal() and int(length) <= RECEIPT_LIMIT),
                        "Pack receipt exceeds 1 MiB or has invalid HTTP length")
                for chunk in iter_binary(response):
                    require(len(data) + len(chunk) <= RECEIPT_LIMIT, "Pack receipt exceeds 1 MiB")
                    data.extend(chunk)
                require(length is None or len(data) == int(length), "Incomplete pack receipt", TransferError)
            return bytes(data), parse_receipt(data)
        except TransferError:
            if attempt == 3:
                raise
            time.sleep(1)
    raise AssertionError("unreachable")


def stream_archive(client, remote, identity, output, partial):
    size, expected = identity["bytes"], identity["sha256"]
    digest = hashlib.sha256()
    received = 0
    last_log = 0
    for attempt in range(1, 4):
        try:
            with client.stream(remote, received) as response:
                if response.status_code == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    require(match is not None and tuple(map(int, match.groups())) == (received, size - 1, size),
                            "Unexpected archive Content-Range", TransferError)
                elif response.status_code == 200:
                    if received:
                        # A server that ignores Range sent a full object. Never append it.
                        received, digest = 0, hashlib.sha256()
                else:
                    raise TransferError(f"Archive request returned HTTP {response.status_code}")
                length = response.headers.get("Content-Length")
                require(length is None or (length.isdecimal() and int(length) == size - received),
                        "Archive HTTP length differs from the pack receipt", TransferError)
                with partial.open("ab" if received else "wb") as stream:
                    for chunk in iter_binary(response):
                        require(received + len(chunk) <= size,
                                "Archive body exceeded its pack receipt length", TransferError)
                        check_space(output, len(chunk) + 2 * RECEIPT_LIMIT)
                        stream.write(chunk)
                        digest.update(chunk)
                        received += len(chunk)
                        if received - last_log >= 128 * CHUNK:
                            print(f"Downloaded {received:,}/{size:,} bytes", flush=True)
                            last_log = received
                    stream.flush()
                    os.fsync(stream.fileno())
            require(received == size, f"Incomplete archive: {received} bytes of {size}", TransferError)
            require(digest.hexdigest() == expected, "Archive SHA-256 does not match pack receipt")
            return
        except TransferError:
            if attempt == 3:
                raise
            if received == size:
                received, digest = 0, hashlib.sha256()
            print(f"Retrying archive stream from byte {received:,} (attempt {attempt + 1}/3)", flush=True)
            time.sleep(1)


def write_file(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_archive(client, run_dir, output, session):
    remote = PurePosixPath(run_dir)
    require(remote.is_absolute() and remote.parts[1:2] == ("content",) and len(remote.parts) >= 3
            and ".." not in remote.parts, "Remote run directory must be an absolute path under /content")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".final-eval-download.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BackupError("Another download already holds this destination") from None
        receipt_bytes, receipt = get_receipt(client, str(remote / RECEIPT))
        identity = receipt["archive"]
        archive, local_receipt = output / identity["name"], output / RECEIPT
        verification_path = output / VERIFICATION
        require(not any(path.is_symlink() for path in (archive, local_receipt, verification_path)),
                "Refusing symlink archive or receipt")
        other_archives = [output / spec[0] for spec in TYPES.values() if spec[0] != identity["name"]]
        require(not any(path.exists() or path.is_symlink() for path in other_archives),
                "Destination already contains a different evaluation archive")
        if local_receipt.exists():
            require(local_receipt.is_file() and local_receipt.stat().st_size == len(receipt_bytes)
                    and local_receipt.read_bytes() == receipt_bytes,
                    "Existing local receipt differs from the runtime pack receipt")
        if archive.exists():
            require(archive.is_file() and archive.stat().st_size == identity["bytes"]
                    and hash_file(archive) == identity["sha256"],
                    "Existing local archive conflicts with pack receipt; leaving it unchanged")
        check_space(output, 2 * RECEIPT_LIMIT + (0 if archive.exists() else identity["bytes"]))
        with tempfile.TemporaryDirectory(prefix=".final-eval-", dir=output) as temp:
            staging = Path(temp)
            if not archive.exists():
                partial = staging / identity["name"]
                stream_archive(client, str(remote / identity["name"]), identity, output, partial)
                require(partial.stat().st_size == identity["bytes"]
                        and hash_file(partial) == identity["sha256"],
                        "On-disk archive verification failed")
                require(not archive.exists() and not archive.is_symlink(), "Destination archive appeared during transfer")
                partial.replace(archive)
                sync_directory(output)
            if not local_receipt.exists():
                write_file(staging / RECEIPT, receipt_bytes)
                (staging / RECEIPT).replace(local_receipt)
                sync_directory(output)
            result = {"status": "verified", "session": session, "remote_run_dir": str(remote),
                      "run_id": receipt["run_id"], "archive": identity,
                      "pack_receipt": {"name": RECEIPT, "bytes": len(receipt_bytes),
                                       "sha256": hashlib.sha256(receipt_bytes).hexdigest()},
                      "checked_at_unix": time.time(), "host_reserve_bytes": MIN_RESERVE,
                      "source_base_revision": receipt["base"]["revision"],
                      "verified_reconstruction_files_in_pack_receipt": len(receipt["reconstructed_files"])}
            check_space(output, RECEIPT_LIMIT)
            write_file(staging / VERIFICATION, (json.dumps(result, indent=2) + "\n").encode())
            (staging / VERIFICATION).replace(verification_path)
            sync_directory(output)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--run-dir", required=True, help="Absolute runtime path under /content")
    parser.add_argument("--destination", required=True, type=Path, help="Host directory dedicated to this run")
    args = parser.parse_args()
    try:
        result = sync_archive(ColabFiles(args.session), args.run_dir, args.destination, args.session)
    except (BackupError, OSError) as exc:
        print(f"Backup not verified: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
