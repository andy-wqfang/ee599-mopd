"""Batch-boundary checkpoint helpers shared by training and CPU tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re

import torch


LOGS = ("training.jsonl", "rollouts.jsonl", "peer_contexts.jsonl")
COUNTERS = ("completed_rollout_batches", "optimizer_steps", "generated_tokens",
            "teacher_scored_tokens", "optimizer_tokens")
FORMAT = 1


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def digest_tree(root: Path, *, suffix=None) -> str:
    """Hash logical paths and contents (including Hub snapshot symlink targets)."""
    if not root.is_dir():
        raise ValueError(f"Expected a local directory for resume identity: {root}")
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
            continue
        if path.is_file() and (suffix is None or path.suffix == suffix):
            files[relative.as_posix()] = sha256_file(path)
    if not files:
        raise ValueError(f"No files found for resume identity: {root}")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def scientific_config(config: dict) -> dict:
    """Allow only location and session controls to differ across restarts."""
    mutable = {"output_dir", "max_rollout_batches", "max_wall_seconds",
               "checkpoint_reserve_seconds", "checkpoint_every_batches", "keep_last_checkpoints",
               "train_jsonl", "models", "verifier_upstream_root"}
    frozen = {key: value for key, value in config.items() if key not in mutable | {"training"}}
    if frozen.get("fixed_probe") is not None:
        frozen["fixed_probe"] = {key: value for key, value in frozen["fixed_probe"].items()
                                 if key != "dev_jsonl"}
    frozen["training"] = {key: value for key, value in config["training"].items()
                          if key not in {"allow_busy_gpu", "checkpoint_every_batches"}}
    return frozen


def fingerprint(config, *, train_hash, versions):
    root = Path(__file__).resolve().parent
    result = {
        "config": scientific_config(config), "train_sha256": train_hash,
        "models": {key: digest_tree(Path(value)) for key, value in config["models"].items()},
        "trainer": digest_tree(root, suffix=".py"),
        "train_cli": sha256_file(root.parent / "scripts" / "train.py"),
        "versions": versions,
    }
    if config.get("fixed_probe") is not None:
        result["fixed_probe_dev_sha256"] = sha256_file(Path(config["fixed_probe"]["dev_jsonl"]))
    if config["extensions"]["rollouts_per_prompt"] > 1:
        result["verifier_upstream"] = digest_tree(Path(config["verifier_upstream_root"]), suffix=".py")
    return result


def capture_rng():
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if len(state["cuda"]) != device_count:
        raise ValueError("Checkpoint CUDA RNG device count does not match this session")
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def log_offsets(output: Path) -> dict:
    offsets = {}
    for name in LOGS:
        path = output / name
        if path.exists():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
                offsets[name] = os.fstat(stream.fileno()).st_size
        else:
            offsets[name] = 0
    return offsets


def rollback_logs(output: Path, offsets: dict) -> None:
    if set(offsets) != set(LOGS):
        raise ValueError("Checkpoint log offsets don't match trainer logs")
    for name, size in offsets.items():
        path = output / name
        if type(size) is not int or size < 0 or (path.stat().st_size if path.exists() else 0) < size:
            raise ValueError(f"Missing committed log bytes in {path}")
        if size:
            with path.open("rb") as stream:
                stream.seek(size - 1)
                if stream.read(1) != b"\n":
                    raise ValueError(f"Checkpoint doesn't align with a log record in {path}")
    for name, size in offsets.items():
        path = output / name
        if path.exists() and path.stat().st_size > size:
            with path.open("r+b") as stream:
                stream.truncate(size)
                os.fsync(stream.fileno())


def latest_boundary(output: Path):
    """Directory rename is the only commit point. Never silently skip damage."""
    candidates = []
    for path in (output / "checkpoints").glob("batch-*"):
        match = re.fullmatch(r"batch-(\d+)", path.name)
        if path.is_dir() and match:
            candidates.append((int(match[1]), path))
    if not candidates:
        raise FileNotFoundError("No committed batch-boundary checkpoint in output_dir")
    count, path = max(candidates)
    receipt = json.loads((path / "checkpoint_receipt.json").read_text())
    if (receipt.get("checkpoint_format") != FORMAT or receipt.get("exact_resume") is not True
            or receipt.get("completed_rollout_batches") != count or receipt.get("partial_batch") is not None
            or not (path / "training_state.pt").is_file()):
        raise ValueError(f"Latest checkpoint does not contain a committed exact resume state: {path}")
    return path, receipt
