"""Publish and restore checksummed checkpoints without touching original runs."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import uuid

MARKER = "BACKUP_COMPLETE.json"
SMALL_FILES = ("resolved_config.json", "status.json", "training.jsonl", "rollouts.jsonl",
               "supervisor.jsonl", "scorer_validation.json")
LOG_DIR = ".run_logs"
LOG_NAMES = {"training.jsonl", "rollouts.jsonl", "peer_contexts.jsonl"}
SMALL_LIMIT = 8 * 1024**2
RESERVE = 256 * 1024**2


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(root):
    found = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Unexpected checkpoint entry: {path}")
        if path.is_file() and path != root / MARKER:
            found[path.relative_to(root).as_posix()] = path
    return found


def receipt(path):
    return json.loads((path / "checkpoint_receipt.json").read_text())


def rank(path):
    r = receipt(path)
    return (int(r["completed_rollout_batches"]), int(r["optimizer_steps"]),
            int(path.name == "final"), path.name)


def exact(path):
    return (receipt(path).get("exact_resume") is True and
            (path / "training_state.pt").is_file())


def candidates(root):
    result = []
    if not root.is_dir():
        return result
    for item in root.iterdir():
        if (item.is_symlink() or not item.is_dir() or
                not re.fullmatch(r"batch-\d+|final(?:-[A-Za-z0-9_-]+)?", item.name)):
            continue
        try:
            rank(item)
            result.append(item)
        except (OSError, ValueError, KeyError, TypeError):
            # A missing or malformed trainer receipt cannot be backed up.
            continue
    return sorted(result, key=rank, reverse=True)


def verify(path):
    manifest = json.loads((path / MARKER).read_text())
    found = files(path)
    expected = manifest["files"]
    if set(found) != set(expected) or "checkpoint_receipt.json" not in expected:
        raise ValueError(f"Unexpected file list in {path}")
    for name, file in found.items():
        if file.stat().st_size != expected[name]["size"] or digest(file) != expected[name]["sha256"]:
            raise ValueError(f"Checksum mismatch: {file}")
    return path


def copy_prefix(source, target, count):
    with source.open("rb") as inp, target.open("wb") as out:
        while count:
            block = inp.read(min(count, 1024**2))
            if not block:
                raise ValueError(f"Missing committed log bytes: {source}")
            out.write(block)
            count -= len(block)


def transfer(source, dest, *, restore=False, run=None, restore_logs=True):
    """Copy to a unique sibling, validate, and publish only after the marker exists."""
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((source / MARKER).read_text())["files"] if restore else None
    found = files(source)
    if "checkpoint_receipt.json" not in found or len(found) < 2:
        raise ValueError(f"Incomplete checkpoint: {source}")
    log_offsets = receipt(source).get("log_offsets") or {}
    if any(name not in LOG_NAMES or type(size) is not int or size < 0
           for name, size in log_offsets.items()):
        raise ValueError("Invalid committed log offsets")
    if not restore and any(name.startswith(LOG_DIR + "/") for name in found):
        raise ValueError("Checkpoint contains a reserved directory")
    need = sum(file.stat().st_size for file in found.values())
    if not restore:
        need += sum(log_offsets.values())
    if shutil.disk_usage(dest.parent).free < need + RESERVE:
        raise OSError(f"Insufficient free space under {dest.parent} for {need} bytes plus reserve")
    stage = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.partial")
    stage.mkdir()
    try:
        manifest = {}
        for name, file in found.items():
            out = stage / name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, out)
            manifest[name] = {"sha256": digest(file), "size": file.stat().st_size}
        if not restore:
            for name, count in log_offsets.items():
                if count == 0:
                    continue
                out = stage / LOG_DIR / name
                out.parent.mkdir(exist_ok=True)
                copy_prefix(run / name, out, count)
                manifest[f"{LOG_DIR}/{name}"] = {"sha256": digest(out), "size": count}
        if source_manifest is not None and source_manifest != manifest:
            raise ValueError(f"Backup manifest does not match source files: {source}")
        (stage / MARKER).write_text(json.dumps({"files": manifest}, indent=2) + "\n")
        verify(stage)
        published_logs = []
        try:
            if restore:
                (stage / MARKER).unlink()
                log_stage = stage / LOG_DIR
                if restore_logs:
                    for name, count in log_offsets.items():
                        if count == 0:
                            continue
                        source_log = log_stage / name
                        log = run / name
                        if source_log.stat().st_size != count:
                            raise ValueError(f"Wrong committed size for {source_log}")
                        if log.exists():
                            prefix = log_stage / f".{name}.prefix"
                            copy_prefix(log, prefix, count)
                            if digest(prefix) != digest(source_log):
                                raise ValueError(f"Existing log differs from backup: {log}")
                        else:
                            # Link on the local filesystem never overwrites a log.
                            log.hardlink_to(source_log)
                            published_logs.append(log)
                if log_stage.exists():
                    shutil.rmtree(log_stage)
            stage.rename(dest)
        except BaseException:
            for log in published_logs:
                log.unlink(missing_ok=True)
            raise
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def copy_small(run, target):
    target.mkdir(parents=True, exist_ok=True)
    for name in SMALL_FILES:
        source = run / name
        if source.is_symlink() or not source.is_file() or source.stat().st_size > SMALL_LIMIT:
            continue
        temporary = target / f".{name}.{uuid.uuid4().hex}.partial"
        try:
            shutil.copyfile(source, temporary)
            temporary.replace(target / name)
        finally:
            temporary.unlink(missing_ok=True)


def backup(run, target, keep=2, verified=None):
    if keep < 2:
        raise ValueError("Retain at least two verified checkpoints")
    verified = {} if verified is None else verified
    if run.resolve().is_relative_to(target.resolve()) or target.resolve().is_relative_to(run.resolve()):
        raise ValueError("Backup and local run directories must be separate")
    notices = []
    try:
        copy_small(run, target)
    except OSError as error:
        notices.append(f"small-file sync failed: {error}")
    checkpoint_root = target / "checkpoints"
    local_root = run / "checkpoints"
    if not local_root.is_dir():
        return notices
    # The trainer uses the same lock before deleting older local commits.
    with (local_root / ".prune.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        local = candidates(local_root)
        if not local:
            return notices
        wanted = local[:keep]
        newest_exact = next((p for p in local if exact(p)), None)
        if newest_exact is not None and newest_exact not in wanted:
            wanted.append(newest_exact)
        for source in wanted:
            dest = checkpoint_root / source.name
            try:
                if not dest.exists():
                    transfer(source, dest, run=run)
                    verified[dest] = (dest / MARKER).stat().st_mtime_ns
                    notices.append(f"published {dest}")
                else:
                    # Same-named checkpoints from another run must not be silently accepted.
                    if receipt(source) != receipt(dest):
                        raise ValueError(f"Conflicting receipts for {dest}")
                    stamp = (dest / MARKER).stat().st_mtime_ns
                    if verified.get(dest) != stamp:
                        verify(dest)
                        verified[dest] = stamp
            except (ValueError, OSError, KeyError) as error:
                verified.pop(dest, None)
                notices.append(f"backup deferred for {source.name}: {error}")
    # Never prune while a desired backup is missing or damaged. Keep the newest
    # exact checkpoint even if an evaluation-only final comes later.
    if any(checkpoint_root / p.name not in verified for p in wanted):
        return notices
    published = candidates(checkpoint_root)
    retained = set(published[:keep]) | {checkpoint_root / p.name for p in wanted}
    # Check all paths that justify a deletion. Unknown/corrupt dirs are left alone.
    for p in retained:
        try:
            if verified.get(p) != (p / MARKER).stat().st_mtime_ns:
                verify(p)
                verified[p] = (p / MARKER).stat().st_mtime_ns
        except (ValueError, OSError, KeyError):
            return notices
    for p in published:
        if p not in retained and (p / MARKER).is_file():
            shutil.rmtree(p)
            verified.pop(p, None)
            notices.append(f"pruned old Drive backup {p}")
    return notices


def restore(target, run, label=None, evaluation=False):
    if run.resolve().is_relative_to(target.resolve()) or target.resolve().is_relative_to(run.resolve()):
        raise ValueError("Backup and local run directories must be separate")
    for p in candidates(target / "checkpoints"):
        if (label and p.name != label) or (not evaluation and not exact(p)):
            continue
        dest = run / "checkpoints" / p.name
        try:
            transfer(p, dest, restore=True, run=run, restore_logs=not evaluation)
            return dest
        except (ValueError, OSError, KeyError) as error:
            if label or isinstance(error, FileExistsError):
                raise
            print(f"Skipping {p}: {error}")
    raise ValueError("No matching verified checkpoint; no original run data was modified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("sync", "restore", "verify"):
        sub = subs.add_parser(action)
        if action == "verify":
            sub.add_argument("checkpoint", type=Path)
        else:
            sub.add_argument("--run", type=Path, required=True)
            sub.add_argument("--backup", type=Path, required=True)
        if action == "sync":
            sub.add_argument("--keep", type=int, default=2)
        if action == "restore":
            sub.add_argument("--checkpoint")
            sub.add_argument("--evaluation", action="store_true", help="Allow an eval-only checkpoint")
    args = parser.parse_args()
    if args.action == "sync":
        notices = backup(args.run, args.backup, args.keep)
        for notice in notices:
            print(notice)
        return 1 if any(n.startswith("backup deferred") for n in notices) else 0
    if args.action == "verify":
        print(verify(args.checkpoint))
    else:
        print(restore(args.backup, args.run, args.checkpoint, args.evaluation))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
