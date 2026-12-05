#!/usr/bin/env python3
"""Verify uploaded Stage 1 artifacts and restore Full C000 without loading a model."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STAGE1_SHA256 = "54728d10c1f33cdef51cd7f5eac4f32ed00faee7e3b8aa50130f6bd1f3f32941"
FULL_C000_SHA256 = "9f52d3fef9b62ed9a814fa0ff7d2e26b239b26bf59f2a05eaa8100e4b06b636b"
DISK_RESERVE = 4 * 1024**3


def fingerprint(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def verify_upload(path, expected):
    item = fingerprint(path)
    if item["sha256"] != expected:
        raise ValueError(f"Upload SHA-256 mismatch for {path}: {item['sha256']} != {expected}")
    print(json.dumps({"verified_upload": str(path), **item}), flush=True)
    return item


def ensure_space(directory, payload_bytes):
    if payload_bytes < 0:
        raise ValueError("Negative payload size")
    free = shutil.disk_usage(directory).free
    needed = payload_bytes + DISK_RESERVE
    if free < needed:
        raise OSError(f"Insufficient space on {directory}: {free} free, need {needed} "
                      f"including {DISK_RESERVE} reserve")
    return {"free_bytes_before_extraction": free, "unpacked_payload_bytes": payload_bytes,
            "reserve_bytes": DISK_RESERVE}


def checked_local(root, relative):
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts or rel.as_posix() != relative or not rel.parts:
        raise ValueError(f"Unsafe relative file path {relative!r}")
    path = root / rel
    if path.resolve() != root.resolve() / rel:
        raise ValueError(f"Refusing to follow symlink at {path}")
    return path


def restore_small(upload, root, locked_files):
    destination = checked_local(root, "artifacts")
    if not locked_files or any(not name.startswith("artifacts/") for name in locked_files):
        raise ValueError("Stage 1 file lock must contain only artifacts/")
    if destination.exists():
        for name, expected in locked_files.items():
            if fingerprint(checked_local(root, name)) != expected:
                raise ValueError(f"Existing artifact differs from lock: {name}")
        return None
    sizes = ensure_space(root, sum(item["bytes"] for item in locked_files.values()))
    with tempfile.TemporaryDirectory(prefix=".stage1-artifacts-", dir=root) as tmp:
        scratch = Path(tmp)
        seen = set()
        with tarfile.open(upload, "r:*") as archive:
            for file in archive:
                name = file.name
                if not file.isfile() or name in seen or name not in locked_files:
                    raise ValueError(f"Unexpected or duplicate archive member {name!r}")
                expected = locked_files[name]
                if file.size != expected["bytes"]:
                    raise ValueError(f"Archive member has wrong size: {name}")
                path = checked_local(scratch, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(file) as source, path.open("xb") as sink:
                    shutil.copyfileobj(source, sink)
                if fingerprint(path) != expected:
                    raise ValueError(f"Unpacked artifact differs from lock: {name}")
                seen.add(name)
        if seen != set(locked_files):
            raise ValueError(f"Missing artifact members: {sorted(set(locked_files) - seen)}")
        (scratch / "artifacts").rename(destination)
    return sizes


def delta_layout(archive_path):
    # Import only the delta format helpers. The actual restore below checks
    # SHA-256 of each reconstructed file, including every safetensors shard.
    if __package__:
        from .delta import MAGIC, read_bytes, read_header
    else:
        from delta import MAGIC, read_bytes, read_header
    with gzip.open(archive_path, "rb") as stream:
        if read_bytes(stream, len(MAGIC)) != MAGIC:
            raise ValueError("Wrong full-delta archive format")
        _, metadata = read_header(stream)
    entries = metadata["files"]
    names = [entry["name"] for entry in entries]
    if len(names) != len(set(names)) or not any(name.endswith(".safetensors") for name in names):
        raise ValueError("Full delta is missing weights or contains duplicate files")
    if any(type(entry["size"]) is not int or entry["size"] < 0 for entry in entries):
        raise ValueError("Invalid full-delta member size")
    return entries


def locked_base(base, expected):
    weights = expected["weights"]
    discovered = {path.name for path in base.glob("*.safetensors")}
    if not weights or discovered != set(weights):
        raise ValueError(f"MixSFT base shard names do not match the pinned model lock: {base}")
    for name, locked in {**expected["metadata"], **weights}.items():
        # Input files may be snapshot symlinks into the approved Hub cache.
        item = fingerprint(base / name)
        if item != locked:
            raise ValueError(f"MixSFT base file differs from pinned revision {expected['revision']}: {name}")
    return weights


def restore_full(archive_path, base, destination, prior, expected_base):
    entries = delta_layout(archive_path)
    for entry in entries:
        checked_local(destination, entry["name"])
    pinned_base = locked_base(base, expected_base)
    if destination.exists():
        if not prior or prior.get("base_shards") != pinned_base:
            raise ValueError(f"Existing {destination} lacks a matching verified restore receipt")
        files = {entry["name"]: fingerprint(checked_local(destination, entry["name"])) for entry in entries}
        if files != prior["files"]:
            raise ValueError("Existing Full C000 checkpoint differs from verified receipt")
        return prior
    destination.parent.mkdir(parents=True, exist_ok=True)
    sizes = ensure_space(destination.parent, sum(entry["size"] for entry in entries))
    print(json.dumps({"preflight_full_delta": str(destination), **sizes}), flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "delta.py"), "restore",
                    "--base", str(base), "--archive", str(archive_path), "--output", str(destination)], check=True)
    files = {entry["name"]: fingerprint(checked_local(destination, entry["name"])) for entry in entries}
    if any(files[entry["name"]]["bytes"] != entry["size"] for entry in entries):
        raise ValueError("Restored checkpoint file sizes differ from archive layout")
    return {"base_shards": pinned_base, "base_revision": expected_base["revision"],
            "base_metadata": expected_base["metadata"], "files": files, "disk_preflight": sizes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage1-archive", type=Path, default=Path("/content/mopd-mechanistic-stage1-artifacts.tar.gz"))
    parser.add_argument("--full-delta", type=Path, default=Path("/content/study1b-C000-seed29-full.delta.gz"))
    parser.add_argument("--base", type=Path, help="MixSFT snapshot, defaults to ROOT/models/student")
    parser.add_argument("--adapters-only", action="store_true", help="Defer restoring Full C000")
    args = parser.parse_args()
    root = args.root.resolve()
    locked_files = json.loads((root / "stage1-artifact-manifest.json").read_text())
    result_path = checked_local(root, "stage1-preparation-receipt.json")
    prior = json.loads(result_path.read_text()) if result_path.exists() else {}
    result = {"schema_version": 1}
    result["stage1_archive"] = verify_upload(args.stage1_archive, STAGE1_SHA256)
    sizes = restore_small(args.stage1_archive, root, locked_files)
    result["stage1_files"] = locked_files
    result["stage1_disk_preflight"] = sizes or prior.get("stage1_disk_preflight")
    if not args.adapters_only:
        result["full_archive"] = verify_upload(args.full_delta, FULL_C000_SHA256)
        # Colab bootstrap may link the whole models directory to its pinned cache.
        model_root = (root / "models").resolve()
        expected_base = json.loads((root / "configs/model-lock.json").read_text())["student"]
        result["full_C000"] = restore_full(args.full_delta, args.base or model_root / "student",
                                            checked_local(model_root, "full-C000"), prior.get("full_C000"),
                                            expected_base)
    elif "full_C000" in prior:
        result.update({key: prior[key] for key in ("full_C000", "full_archive")})
    with tempfile.NamedTemporaryFile(dir=root, prefix=".stage1-preparation-receipt-", mode="w", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temp.replace(result_path)
        finally:
            temp.unlink(missing_ok=True)
    print(json.dumps({"receipt": str(result_path), "full_restored": "full_C000" in result}), flush=True)


if __name__ == "__main__":
    main()
