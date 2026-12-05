#!/usr/bin/env python3
"""Stream a completed evaluator output bundle and verify its remote byte receipt."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tempfile
import time

if __package__:
    from .download_final_eval import (BackupError, ColabFiles, RECEIPT_LIMIT, TransferError, check_space,
                                     hash_file, iter_binary, require, stream_archive, sync_directory,
                                     valid_digest, valid_file_map, write_file)
else:
    from download_final_eval import (BackupError, ColabFiles, RECEIPT_LIMIT, TransferError, check_space,
                                    hash_file, iter_binary, require, stream_archive, sync_directory,
                                    valid_digest, valid_file_map, write_file)


RECEIPT = "evaluation-backup-receipt.json"
VERIFICATION = "evaluation-backup-verified.json"
FILES = ("manifest.json", "runtime.json", "summary.json", "responses.jsonl")


def get_receipt(client, remote):
    for attempt in range(1, 4):
        try:
            with client.stream(remote, 0) as response:
                require(response.status_code != 404, "No committed evaluation backup receipt exists")
                require(response.status_code == 200,
                        f"Evaluation receipt returned HTTP {response.status_code}", TransferError)
                data = bytearray()
                length = response.headers.get("Content-Length")
                require(length is None or (length.isdecimal() and int(length) <= RECEIPT_LIMIT),
                        "Invalid evaluation receipt HTTP length")
                for chunk in iter_binary(response):
                    require(len(data) + len(chunk) <= RECEIPT_LIMIT, "Evaluation receipt exceeds size cap")
                    data.extend(chunk)
                require(length is None or len(data) == int(length), "Incomplete evaluation receipt", TransferError)
            break
        except TransferError:
            if attempt == 3:
                raise
            time.sleep(1)
    try:
        receipt = json.loads(data)
    except ValueError:
        raise BackupError("Evaluation backup receipt is not valid JSON") from None
    require(isinstance(receipt, dict) and type(receipt.get("format")) is int and receipt["format"] == 1
            and receipt.get("status") == "complete" and receipt.get("kind") == "evaluator-output-transport"
            and type(receipt.get("resolved_responses")) is int and receipt["resolved_responses"] > 0
            and valid_digest(receipt.get("manifest_sha256")), "Invalid completed-evaluation receipt")
    files = receipt.get("files")
    require(valid_file_map(files) and set(files) == set(FILES) and all(x["bytes"] > 0 for x in files.values()),
            "Unexpected transport inventory in evaluation receipt")
    return bytes(data), receipt


def verify_existing(destination, raw, files):
    require(destination.is_dir() and not destination.is_symlink(), "Existing destination is not a real directory")
    require({p.name for p in destination.iterdir()} == set(FILES) | {RECEIPT, VERIFICATION},
            "Existing destination does not match the expected backup inventory")
    local = destination / RECEIPT
    require(local.is_file() and not local.is_symlink() and local.stat().st_size == len(raw)
            and local.read_bytes() == raw, "Existing destination conflicts with remote evaluation receipt")
    for name, entry in files.items():
        path = destination / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == entry["bytes"]
                and hash_file(path) == entry["sha256"], f"Existing destination has conflicting {name}")
    marker = destination / VERIFICATION
    require(marker.is_file() and not marker.is_symlink() and marker.stat().st_size <= RECEIPT_LIMIT,
            "Existing evaluation backup lacks a real verification receipt")
    result = json.loads(marker.read_text(encoding="utf-8"))
    require(isinstance(result, dict) and result.get("status") == "verified"
            and result.get("receipt_sha256") == hashlib.sha256(raw).hexdigest() and result.get("files") == files,
            "Existing verification receipt conflicts with remote evidence")
    return result


def sync_evaluation(client, run_dir, destination, session):
    remote = PurePosixPath(run_dir)
    require(remote.is_absolute() and remote.parts[1:2] == ("content",) and len(remote.parts) >= 3
            and ".." not in remote.parts, "Remote evaluation directory must be under /content")
    destination = Path(destination)
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    lock_path = parent / ("." + destination.name + ".evaluation-download.lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BackupError("Another download already holds this evaluation destination") from None
        raw, receipt = get_receipt(client, str(remote / RECEIPT))
        files = receipt["files"]
        if destination.exists() or destination.is_symlink():
            return verify_existing(destination, raw, files)
        check_space(parent, sum(entry["bytes"] for entry in files.values()) + 2 * RECEIPT_LIMIT)
        with tempfile.TemporaryDirectory(prefix=".evaluation-download-", dir=parent) as temp:
            staging = Path(temp) / "ready"
            staging.mkdir()
            for name in FILES:
                path = staging / name
                identity = files[name]
                stream_archive(client, str(remote / name), identity, staging, path)
                require(path.stat().st_size == identity["bytes"] and hash_file(path) == identity["sha256"],
                        f"On-disk evaluation file verification failed: {name}")
            check_space(parent, 2 * RECEIPT_LIMIT)
            result = {"status": "verified", "session": session, "remote_run_dir": str(remote),
                      "receipt_sha256": hashlib.sha256(raw).hexdigest(), "manifest_sha256": receipt["manifest_sha256"],
                      "resolved_responses": receipt["resolved_responses"], "files": files,
                      "verified_at_unix": time.time()}
            write_file(staging / RECEIPT, raw)
            write_file(staging / VERIFICATION, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
            sync_directory(staging)
            require(not destination.exists() and not destination.is_symlink(),
                    "Evaluation backup destination appeared during transfer")
            staging.rename(destination)
            sync_directory(parent)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--destination", type=Path, required=True, help="New dedicated evaluation backup directory")
    args = parser.parse_args()
    try:
        result = sync_evaluation(ColabFiles(args.session), args.run_dir, args.destination, args.session)
    except (BackupError, OSError, ValueError) as exc:
        print(f"Evaluation backup not verified: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
