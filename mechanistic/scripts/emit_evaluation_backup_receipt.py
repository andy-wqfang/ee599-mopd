#!/usr/bin/env python3
"""Seal transport hashes for the raw artifacts of an already completed evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import os

if __package__:
    from .evaluate_domains import object_hash, output_lock
else:
    from evaluate_domains import object_hash, output_lock


FILES = ("manifest.json", "runtime.json", "summary.json", "responses.jsonl")
RECEIPT = "evaluation-backup-receipt.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stamp(path):
    require(path.is_file() and not path.is_symlink(), f"Missing real evaluation file: {path.name}")
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def response_stats(path, manifest_sha):
    digest = hashlib.sha256()
    attempts, terminal = {}, set()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            require(line.endswith(b"\n") and bool(line.strip()), "Unexpected blank or partial response record")
            item = json.loads(line)
            request, attempt = item["request_id"], item["attempt"]
            require(isinstance(request, str) and bool(request) and request not in terminal
                    and type(attempt) is int and attempt == attempts.get(request, 0) + 1
                    and item["manifest_sha256"] == manifest_sha,
                    "Response attempts are not a unique contiguous evaluation stream")
            attempts[request] = attempt
            state = item["request_status"]
            if state == "interrupted":
                require(item["verification"]["status"] == "interrupted", "Invalid interrupted record")
            else:
                require(state == "resolved" and item["verification"]["status"] in ("pass", "fail"),
                        "Unresolved or unscored record in completed evaluation")
                terminal.add(request)
    require(attempts.keys() == terminal, "Evaluation still has unfinished response requests")
    return digest.hexdigest(), len(terminal)


def emit_receipt(output):
    output = Path(output).resolve(strict=True)
    require(output.is_dir(), "Evaluation output must be an existing directory")
    with output_lock(output):
        before = {name: stamp(output / name) for name in FILES}
        manifest = object_hash(read(output / "manifest.json"))
        summary = read(output / "summary.json")
        require(summary["status"] == "complete" and summary["manifest_sha256"] == manifest
                and type(summary["expected_responses"]) is int and summary["expected_responses"] > 0
                and type(summary["resolved_responses"]) is int
                and summary["expected_responses"] == summary["resolved_responses"],
                "Evaluation summary is not complete or does not match its manifest")
        files = {}
        for name in FILES:
            if name == "responses.jsonl":
                sha, resolved = response_stats(output / name, manifest)
                require(resolved == summary["resolved_responses"],
                        "Raw resolved response count does not match the completed summary")
            else:
                with (output / name).open("rb") as stream:
                    sha = hashlib.file_digest(stream, "sha256").hexdigest()
            require(before[name][2] > 0 and stamp(output / name) == before[name],
                    f"File changed while sealing evaluation evidence: {name}")
            files[name] = {"bytes": before[name][2], "sha256": sha}
        require(all(stamp(output / name) == before[name] for name in FILES),
                "Evaluation inputs changed before receipt publication")
        receipt = {"format": 1, "status": "complete", "kind": "evaluator-output-transport",
                   "manifest_sha256": manifest, "resolved_responses": resolved, "files": files}
        destination = output / RECEIPT
        require(not destination.is_symlink(), "Refusing symlink evaluation receipt")
        if destination.exists():
            require(destination.is_file() and read(destination) == receipt,
                    "Prior evaluation backup receipt differs from current files")
            return receipt
        fd, name = tempfile.mkstemp(prefix=".evaluation-backup-", dir=output)
        path = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.link(path, destination)
            descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            path.unlink(missing_ok=True)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Completed evaluation output directory")
    args = parser.parse_args()
    print(json.dumps(emit_receipt(args.output), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
