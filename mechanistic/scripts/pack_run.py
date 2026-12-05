#!/usr/bin/env python3
"""Create a verified, weights-only evaluation backup of a completed training run."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3
MIN_RESERVE = 4 * GIB
DELTA_RECORD = re.compile(r"(?:packed|verified) ([^\n]+) \((\d+) bytes, sha256 ([0-9a-f]{64})\)")
FULL_WEIGHT = re.compile(r"model(?:-\d+-of-\d+)?\.safetensors")
PEFT_WEIGHT = re.compile(r"adapter_model(?:-\d+-of-\d+)?\.safetensors")
RESUME_STATE = "training_state.pt"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fingerprint(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def verify_base(base, lock_path):
    entry = read_json(lock_path)["student"]
    sha_lock = sha_file(lock_path)
    expected = entry["weights"] | entry["metadata"]
    weights = {p.name for p in base.glob("*.safetensors")}
    require(weights and weights == {name for name in entry["weights"] if name.endswith(".safetensors")},
            "Local base safetensor inventory does not match student model lock")
    fingerprints = {}
    for name, identity in sorted(expected.items()):
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name), f"Unexpected base asset name: {name}")
        path = base / name
        before = fingerprint(path)
        require(before[2] == identity["bytes"] and sha_file(path) == identity["sha256"] and
                fingerprint(path) == before, f"Pinned student base identity mismatch: {name}")
        fingerprints[name] = before
    require(sha_file(lock_path) == sha_lock, "Model lock changed while checking base")
    return {"repo_id": entry["repo_id"], "revision": entry["revision"], "model_lock_sha256": sha_lock,
            "files": expected}, fingerprints


def inspect_final(run, base_revision):
    config_path = run / "resolved_config.json"
    status_path = run / "status.json"
    for path in (config_path, status_path):
        require(path.is_file() and not path.is_symlink(), f"Missing real run metadata file: {path.name}")
    config, status = [read_json(p) for p in (config_path, status_path)]
    kind = config["parameterization"]
    require(kind in {"full", "lora"} and status["parameterization"] == kind, "Unsupported parameterization")
    require(config["run_id"] == status["run_id"], "Run identity mismatch")
    require(config["model_revisions"]["student"] == base_revision, "Resolved config does not name the pinned base revision")
    max_batches = config["max_rollout_batches"]
    require(status["status"] == "complete" and max_batches > 0 and
            max_batches == status["completed_rollout_batches"] and status["partial_batch"] is None,
            "Run lacks a complete final boundary")
    # The trainer names its terminal exact-state checkpoint batch-NNNNN.
    # Weights-only full runs instead write checkpoints/final.
    last = Path(status["latest_checkpoint"])
    label = last.name
    require(label in {"final", f"batch-{max_batches:05d}"} and
            last == Path(config["output_dir"]) / "checkpoints" / label,
            "Status does not name this run's terminal checkpoint")
    final = run / "checkpoints" / label
    final_receipt_path = final / "checkpoint_receipt.json"
    require(final.is_dir() and not final.is_symlink() and not final.parent.is_symlink(),
            "Expected a real run-local terminal checkpoint directory")
    require(final_receipt_path.is_file() and not final_receipt_path.is_symlink(),
            "Missing real checkpoint receipt")
    receipt = read_json(final_receipt_path)
    require(receipt["run_id"] == config["run_id"] and max_batches == receipt["completed_rollout_batches"] and
            status["optimizer_steps"] == receipt["optimizer_steps"] > 0 and receipt["partial_batch"] is None,
            "Checkpoint receipt is not the completed run boundary")
    digest_key = "student_sha256" if kind == "full" else "adapter_sha256"
    require(re.fullmatch(r"[0-9a-f]{64}", receipt[digest_key]) and
            status[f"final_{digest_key}"] == receipt[digest_key], "Checkpoint/status parameter hash mismatch")
    selected, excluded = {}, []
    weights = FULL_WEIGHT if kind == "full" else PEFT_WEIGHT
    for path in sorted(final.iterdir()):
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", path.name) and path.is_file()
                and not path.is_symlink(), f"Unexpected nonregular checkpoint entry: {path.name}")
        if path.name == RESUME_STATE:
            excluded.append(path.name)
            continue
        if path.suffix not in {".json", ".safetensors", ".model", ".txt", ".md", ".jinja", ".tiktoken"}:
            raise ValueError(f"Unrecognized final file {path.name}; manual review before packaging")
        require(path.suffix != ".safetensors" or weights.fullmatch(path.name),
                f"Unexpected checkpoint weight filename: {path.name}")
        selected[path.name] = path
    require(any(weights.fullmatch(name) for name in selected), "No evaluation checkpoint weights")
    meta = {"checkpoint_receipt.json", "config.json" if kind == "full" else "adapter_config.json", "tokenizer_config.json"}
    require(meta <= selected.keys() and any(name in selected for name in ("tokenizer.json", "tokenizer.model", "vocab.json")),
            "Missing configuration or tokenizer evaluation assets")
    hashes = {p.name: sha_file(p) for p in (config_path, status_path)}
    return final, selected, excluded, kind, digest_key, receipt, hashes


def check_space(run, required=0):
    free = shutil.disk_usage(run).free
    if free < MIN_RESERVE + required:
        raise OSError(f"Insufficient staging space: {free} bytes free; need {MIN_RESERVE + required} "
                      f"bytes including the 4 GiB reserve")
    return free


def delta_records(stderr, action):
    entries = {}
    for line in stderr.splitlines():
        match = DELTA_RECORD.fullmatch(line)
        if not match:
            continue
        name, size, digest = match.groups()
        require(line.startswith(action + " ") and name not in entries, "Unexpected delta verification record")
        entries[name] = {"bytes": int(size), "sha256": digest}
    require(entries, f"No {action} records from delta.py")
    return entries


def run_delta(args):
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/delta.py"), *map(str, args)], text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    print(proc.stderr, end="", file=sys.stderr, flush=True)
    if proc.returncode:
        raise RuntimeError(f"delta.py {args[0]} failed with exit code {proc.returncode}")
    return proc.stderr


def delta_pack(base, stage, archive, level):
    packed = delta_records(run_delta(["pack", "--base", base, "--checkpoint", stage,
                                      "--output", archive, "--gzip-level", level]), "packed")
    verified = delta_records(run_delta(["verify", "--base", base, "--archive", archive]), "verified")
    require(packed == verified, "Pack and reconstructed delta checksums differ")
    return verified


def lora_pack(stage, archive, level):
    expected = {}
    with archive.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=level,
                                                  mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as tar:
            for path in sorted(stage.iterdir()):
                expected[path.name] = {"bytes": path.stat().st_size, "sha256": sha_file(path)}
                info = tar.gettarinfo(str(path), arcname=path.name)
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                with path.open("rb") as source:
                    tar.addfile(info, source)
    reconstructed = {}
    with tarfile.open(archive, mode="r:gz") as tar:
        for member in tar:
            require(member.isfile() and member.name in expected and member.name not in reconstructed,
                    f"Unexpected adapter archive member: {member.name}")
            with tar.extractfile(member) as stream:
                reconstructed[member.name] = {"bytes": member.size,
                                              "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    # Traverse the gzip trailer as well as checking every tar member.
    with gzip.open(archive, "rb") as stream:
        while stream.read(1024 * 1024):
            pass
    require(reconstructed == expected, "Reconstructed adapter archive checksums differ")
    return reconstructed


def write_receipt(path, receipt):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def pack_run(run, base, model_lock, level):
    run, base = run.resolve(strict=True), base.resolve(strict=True)
    require(run.is_dir() and base.is_dir(), "Run and pinned base must be directories")
    receipt_path = run / "final-eval-archive.json"
    with (run / ".pack-final.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("final-eval-archive.json", "final-eval.delta.gz", "final-eval.tar.gz"):
            if (run / name).exists() or (run / name).is_symlink():
                raise FileExistsError(f"Archive or receipt already exists: {run / name}")
        check_space(run)
        model_lock = model_lock.resolve(strict=True)
        final, selected, excluded, kind, digest_key, final_receipt, log_metadata = inspect_final(
            run, read_json(model_lock)["student"]["revision"])
        baseline, base_before = verify_base(base, model_lock)
        before = {name: fingerprint(path) for name, path in selected.items()}
        total = sum(value[2] for value in before.values())
        # Conservative worst-case compressed staging allowance, including stream/tar headers.
        estimate = total + total // 50 + len(before) * 64 * 1024 + 1024 * 1024
        free_before = check_space(run, estimate)
        name = "final-eval.delta.gz" if kind == "full" else "final-eval.tar.gz"
        with tempfile.TemporaryDirectory(prefix=".pack-final-", dir=run) as temp:
            work = Path(temp)
            stage = work / "files"
            stage.mkdir()
            # Hard links keep staging on the original filesystem without copying model payload.
            for member, path in selected.items():
                os.link(path, stage / member)
            # Creating hard links updates ctime. Capture the post-staging state for mutation checks.
            linked = {member: fingerprint(path) for member, path in selected.items()}
            require(all(linked[k][:4] == before[k][:4] for k in before),
                    "Checkpoint changed during staging")
            archive = work / name
            files = (delta_pack(base, stage, archive, level) if kind == "full"
                     else lora_pack(stage, archive, level))
            require(set(files) == set(selected) and all(item["bytes"] == before[member][2]
                    for member, item in files.items()), "Reconstructed inventory differs from staged checkpoint")
            require(all(fingerprint(path) == linked[member] for member, path in selected.items()) and
                    all(fingerprint(base / member) == signature for member, signature in base_before.items()) and
                    all(sha_file(run / member) == digest for member, digest in log_metadata.items()),
                    "Checkpoint, run metadata, or pinned base changed during compression")
            require(files["checkpoint_receipt.json"]["sha256"] == sha_file(final / "checkpoint_receipt.json"),
                    "Checkpoint receipt changed during archive verification")
            free_after = check_space(run)
            with archive.open("rb") as stream:
                compressed_digest = hashlib.file_digest(stream, "sha256").hexdigest()
                os.fsync(stream.fileno())
            result = {
                "format": 1, "run_id": final_receipt["run_id"], "parameterization": kind,
                "purpose": "weights-only evaluation backup", "exact_resume_supported": False,
                "not_archived": excluded, "archive": {"name": name, "bytes": archive.stat().st_size,
                                                     "sha256": compressed_digest},
                "codec": "MOPD-checkpoint-delta-v1+gzip" if kind == "full" else "tar+gzip",
                "base": baseline, "checkpoint_relative_path": final.relative_to(run).as_posix(),
                "checkpoint_identity": {key: final_receipt[key] for key in
                                        ("checkpoint_format", "optimizer_steps", "completed_rollout_batches", digest_key)},
                "source_receipt_exact_resume": final_receipt["exact_resume"],
                "run_metadata_sha256": log_metadata, "reconstructed_files": files,
                "remote_disk": {"before_staging_free_bytes": free_before, "after_archive_free_bytes": free_after,
                                "reserve_bytes": MIN_RESERVE, "staging_upper_estimate_bytes": estimate},
            }
            staged_receipt = work / receipt_path.name
            write_receipt(staged_receipt, result)
            # Each publication is atomic and no-clobber. Receipt is the commit marker.
            published = run / name
            os.link(archive, published)
            try:
                fsync_dir(run)
                os.link(staged_receipt, receipt_path)
            except BaseException:
                with contextlib.suppress(FileNotFoundError):
                    published.unlink()
                raise
            fsync_dir(run)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--model-lock", type=Path, default=ROOT / "configs/model-lock.json")
    parser.add_argument("--gzip-level", type=int, choices=range(1, 10), default=3)
    args = parser.parse_args()
    result = pack_run(args.run_dir, args.base, args.model_lock, args.gzip_level)
    print(json.dumps({"archive": result["archive"], "receipt": "final-eval-archive.json",
                      "run_id": result["run_id"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
