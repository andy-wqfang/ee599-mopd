"""Preserve only the known zero-progress Stage 2 pilot attempt on Colab."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import time


ROOT = Path("/content/mopd-mechanistic")
RUN = "pilot-full-C100-lr1e6-seed29-b2"
JOB = "train-pilot-full-c100-lr1e6"
ATTEMPT = "2a27b17e67414de0a3e9d4de421a50ec"
ARCHIVE_RECEIPT = "failed-attempt-archive-receipt.json"
ZERO = ("completed_rollout_batches", "optimizer_steps", "generated_tokens",
        "teacher_scored_tokens", "optimizer_tokens", "checkpoint_completed_rollout_batches")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def genuine_file(path):
    return path.is_file() and not path.is_symlink()


def read_json(path):
    require(genuine_file(path), f"Missing or nonregular evidence file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path):
    require(path.is_dir() and not path.is_symlink(), "Expected a real failed run directory")
    inventory = {}
    for location, dirs, filenames in os.walk(path, followlinks=False):
        folder = Path(location)
        for name in dirs:
            p = folder / name
            require(stat.S_ISDIR(p.lstat().st_mode), f"Unexpected nested directory type: {p}")
        for name in filenames:
            p = folder / name
            suffix = p.suffix.lower()
            relative = p.relative_to(path)
            require(genuine_file(p), f"Unexpected nested file type: {p}")
            if relative.as_posix() == ARCHIVE_RECEIPT:
                continue
            require("checkpoints" not in relative.parts and
                    suffix not in {".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".gguf", ".delta", ".gz"}
                    and name != "final-eval-archive.json",
                    f"Checkpoint or archive payload present: {p}")
            require(name != "rollouts.jsonl" or p.stat().st_size == 0, "Nonempty rollout log present")
            inventory[relative.as_posix()] = {"bytes": p.stat().st_size, "sha256": digest(p)}
    control = path / "control" / JOB
    receipt = read_json(control / "receipt.json")
    require(receipt.get("job_id") == JOB and receipt.get("attempt") == ATTEMPT
            and receipt.get("phase") == "finished" and type(receipt.get("returncode")) is int
            and receipt["returncode"] == 1 and receipt.get("stop_reason") is None
            and receipt.get("error") is None, "Controller receipt is not the exact terminal failed attempt")
    require(read_json(control / "status.json") == receipt, "Controller heartbeat does not match terminal receipt")
    status = read_json(path / "status.json")
    require(status.get("run_id") == RUN and status.get("status") == "failed"
            and "partial_batch" in status and status["partial_batch"] is None
            and not status.get("latest_checkpoint")
            and all(type(status.get(key)) is int and status[key] == 0 for key in ZERO),
            "Trainer status does not establish zero progress and no checkpoint")
    failure = status.get("failure", {})
    require(isinstance(failure, dict) and failure.get("phase") == "fixed_probe_teacher_cache"
            and failure.get("type") == "RuntimeError"
            and failure.get("message") == "No available kernel. Aborting execution.",
            "Unexpected pilot failure; manual review required")
    config = read_json(path / "resolved_config.json")
    require(config.get("run_id") == RUN and config.get("output_dir") == f"runs/{RUN}"
            and config.get("parameterization") == "full" and config.get("max_rollout_batches") == 2,
            "Resolved run config does not identify the intended full pilot")
    with (path / "training.jsonl").open(encoding="utf-8") as handle:
        entries = [json.loads(line) for line in handle if line.strip()]
    require(bool(entries) and entries[-1].get("event") == "run_finished"
            and entries[-1].get("run_id") == RUN and entries[-1].get("status") == "failed"
            and entries[-1].get("completed_rollout_batches") == 0
            and entries[-1].get("optimizer_steps") == 0 and entries[-1].get("return_code") == 1,
            "Training log does not end at the same zero-progress failure")
    return inventory, {key: status[key] for key in ZERO}, {
        key: failure[key] for key in ("phase", "type", "message")
    }


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def archive(root=ROOT):
    runs = root / "runs"
    require(runs.is_dir() and runs.resolve() == runs,
            "Run parent must be a genuine directory at the expected path")
    source = runs / RUN
    lock_path = runs / f".archive-{ATTEMPT}.lock"
    with os.fdopen(os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        parent = runs / "failed-attempts"
        target = parent / f"{RUN}-{ATTEMPT}"
        require(not parent.is_symlink() and not target.is_symlink() and not source.is_symlink(),
                "Unexpected symlink in source or archive paths")
        if source.exists():
            require(not target.exists() and not (source / ARCHIVE_RECEIPT).exists(),
                    "Archive destination or source marker already exists")
            evidence = verify(source)
            parent.mkdir(exist_ok=True)
            source.rename(target)
            fsync_dir(parent)
            fsync_dir(runs)
            require(verify(target) == evidence, "Archive inventory changed across the atomic move")
        else:
            # A repeated invocation can finish receipt publication if the prior move already succeeded.
            require(target.is_dir(), "Neither original failed run nor archived attempt exists")
            evidence = verify(target)
        files, progress, failure = evidence
        result = {"status": "archived_failed_zero_progress_attempt", "job_id": JOB, "attempt": ATTEMPT,
                  "run_id": RUN, "original_run_dir": str(source), "archived_run_dir": str(target),
                  "controller_returncode": 1, "failure": failure, "progress": progress,
                  "checkpoint_weights_present": False, "files": files, "relaunch_requested": False}
        published = target / ARCHIVE_RECEIPT
        if published.exists():
            existing = read_json(published)
            require(all(existing.get(key) == value for key, value in result.items()),
                    "Existing archive receipt disagrees with archive evidence")
            return existing
        result["archived_at_unix"] = time.time()
        fd, name = tempfile.mkstemp(prefix=".archive-receipt-", dir=parent)
        staged = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            staged.replace(published)
            fsync_dir(target)
            fsync_dir(parent)
        finally:
            if staged.exists():
                staged.unlink()
        return result


if __name__ == "__main__":
    print(json.dumps(archive(), sort_keys=True), flush=True)
