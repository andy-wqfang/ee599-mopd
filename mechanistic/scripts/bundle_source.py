#!/usr/bin/env python3
"""Produce a deterministic, manifest-verified source-only Colab bundle."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "mopd-mechanistic"
SOURCE_DIRS = {"configs": {".json"}, "scripts": {".py"}, "src": {".py"},
               "tests": {".py"}, "host": {".py", ".md", ".txt"}}
DATA_FILES = {"dev.jsonl", "dev-decoder-cost-pilot.jsonl", "dev-decoder-cost-pilot-manifest.json",
              "manifest.json", "screen.jsonl", "screen_if.jsonl",
              "screen_math.jsonl", "stage1-pilot.jsonl", "train.jsonl"}
QUEUE_FILES = {"stage1a-full.json", "stage1a-pilot.json", "stage1b-full.json", "stage1b-pilot.json",
               "full-C100-pilot-dev-responses.jsonl"}
ROOT_FILES = {"stage1-artifact-manifest.json", "requirements.txt", "README.md",
              "EXECUTION_DECISIONS.md", "STAGE1-PROBES.md", "AGY_HANDOFF.md"}


def source_paths():
    def visible(path):
        return not any(part.startswith(".") or part in {"__pycache__", "runs", "artifacts", "host-logs", "credentials"}
                       for part in path.relative_to(ROOT).parts)

    files = [path for path in ROOT.iterdir()
             if visible(path) and path.name in ROOT_FILES]
    files += [ROOT / "data" / name for name in DATA_FILES if (ROOT / "data" / name).exists()]
    queues = ROOT / "host" / "queues"
    files += [queues / name for name in QUEUE_FILES if (queues / name).exists()]
    for directory, extensions in SOURCE_DIRS.items():
        files.extend(path for path in (ROOT / directory).rglob("*")
                     if visible(path) and path.suffix in extensions
                     and "test_final" not in path.stem.lower())
    for path in files:
        if not path.is_file() or path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Source inputs must be regular, non-symlink files: {path}")
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def add(archive, relative, payload, mode=0o644):
    member = tarfile.TarInfo(f"{PREFIX}/{relative}")
    member.size = len(payload)
    member.mode = mode
    archive.addfile(member, io.BytesIO(payload))


def bundle(output):
    manifest = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = source_paths()
    if output.resolve() in paths:
        raise ValueError("Output would replace a source input")
    fd, filename = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    temp = Path(filename)
    try:
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
                    for path in paths:
                        relative = path.relative_to(ROOT).as_posix()
                        payload = path.read_bytes()
                        manifest[relative] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                        add(archive, relative, payload, 0o755 if path.stat().st_mode & 0o111 else 0o644)
                    payload = (json.dumps({"schema_version": 1, "files": manifest}, indent=2, sort_keys=True) + "\n").encode()
                    add(archive, "SOURCE_MANIFEST.json", payload)
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"archive": str(output.resolve()), "files": len(manifest),
            "bytes": output.stat().st_size, "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(bundle(args.output)))


if __name__ == "__main__":
    main()
