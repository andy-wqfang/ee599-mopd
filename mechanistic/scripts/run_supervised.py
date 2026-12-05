"""Keep one foreground trainer alive, report progress, and back up durable checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import sys
import time

from backup import MARKER, backup, candidates, exact, receipt
from monitor import snapshot
from train import resolve_config


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _counters(text):
    result = {}
    for line in (text or "").splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdigit():
            result[fields[0]] = int(fields[1])
    return result


def memory_cgroup_paths(proc=Path("/proc/self")):
    """Find visible cgroup v2 layers, including a namespaced root mount."""
    groups = (_read(proc / "cgroup") or "").splitlines()
    own = next((line.split(":", 2)[2] for line in groups if line.startswith("0::")), None)
    if own is None:
        return ()
    group = PurePosixPath(own)
    paths = set()
    for line in (_read(proc / "mountinfo") or "").splitlines():
        fields, _, kind = line.partition(" - ")
        fields = fields.split()
        if not kind.startswith("cgroup2 ") or len(fields) < 5:
            continue
        mount_root, mountpoint = PurePosixPath(fields[3]), Path(fields[4])
        if group.is_relative_to(mount_root):
            current = mountpoint / group.relative_to(mount_root)
        elif group == PurePosixPath("/"):
            current = mountpoint
        else:
            continue
        while current.is_relative_to(mountpoint):
            if (current / "memory.current").is_file():
                paths.add(current.resolve())
            if current == mountpoint:
                break
            current = current.parent
    return tuple(sorted(paths))


def memory_cgroup_snapshot(paths):
    receipts = {}
    for path in paths:
        stat = _counters(_read(path / "memory.stat"))
        events = _counters(_read(path / "memory.events"))
        fields = {}
        for key in ("current", "peak", "max"):
            value = _read(path / f"memory.{key}")
            fields[key + "_bytes"] = int(value) if value is not None and value.isdigit() else value
        fields["anon_bytes"] = stat.get("anon")
        fields["file_bytes"] = stat.get("file")
        fields["events"] = events
        fields["cpu_max"] = _read(path / "cpu.max")
        receipts[str(path)] = fields
    return receipts


def supervise(args):
    config_path = args.config.resolve()
    config = resolve_config(json.loads(config_path.read_text()))
    run = Path(config["output_dir"]).resolve()
    if args.backup:
        target = args.backup.resolve()
        if target.is_relative_to(run) or run.is_relative_to(target):
            raise ValueError("Backup and local run directories must be separate")
    else:
        target = None
    stop_file = args.stop_file or run / "STOP"
    if stop_file.exists():
        raise FileExistsError(f"Remove existing stop file before launch: {stop_file}")
    run.mkdir(parents=True, exist_ok=True)
    lock_path = args.lock_file or run.parent / ".ee599-training.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another training job holds {lock_path}") from None
        return launch(args, config_path, config, run, target, stop_file, lock)


def launch(args, config_path, config, run, target, stop_file, lock):
    command = [sys.executable, "-u", str(Path(__file__).with_name("train.py")),
               "--config", str(config_path)]
    if args.resume:
        command.append("--resume")
    cancelled = None

    def request_stop(number, _frame):
        nonlocal cancelled
        cancelled = f"signal {number}"

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)

    print(f"Starting foreground trainer in {run}. Stop file is {stop_file}.", flush=True)
    # The trainer keeps the lock even if the supervisor disappears unexpectedly.
    environment = os.environ.copy()
    for name, value in config.get("allocator_environment", {}).items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = value
    child = subprocess.Popen(command, start_new_session=True, pass_fds=(lock.fileno(),),
                             env=environment)
    started = time.monotonic()
    deadline = started + config["max_wall_seconds"]
    next_beat = 0
    cgroup_paths = memory_cgroup_paths()
    stopping = None
    verified = {}
    future = None

    def finish_backup(task):
        try:
            for message in task.result():
                print(message, flush=True)
        except Exception as error:
            print(f"Backup pass failed: {error}", file=sys.stderr, flush=True)

    def record_sample(now, *, final=False):
        beat = snapshot(run) | {"trainer_pid": child.pid,
                                "elapsed_seconds": round(now - started),
                                "cgroup_memory": memory_cgroup_snapshot(cgroup_paths)}
        if final:
            beat["trainer_returncode"] = child.returncode
        line = json.dumps(beat)
        print(line, flush=True)
        with (run / "supervisor.jsonl").open("a") as stream:
            stream.write(line + "\n")

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            while child.poll() is None:
                now = time.monotonic()
                if now >= next_beat:
                    record_sample(now)
                    if future is not None and future.done():
                        finish_backup(future)
                        future = None
                    if target is not None and future is None:
                        future = executor.submit(backup, run, target, args.keep, verified)
                    next_beat = now + args.interval
                reason = cancelled or ("stop file" if stop_file.exists() else None)
                if not reason and now >= deadline:
                    reason = "walltime reached"
                if reason and stopping is None:
                    stopping = now
                    print(f"{reason}. Asking trainer to stop at a safe boundary.", flush=True)
                    child.terminate()
                if stopping is not None and now > stopping + args.grace_seconds:
                    print("Grace period expired. Keeping the last committed checkpoint.", flush=True)
                    child.kill()
                time.sleep(1)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=args.grace_seconds)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            if future is not None:
                finish_backup(future)
            if target is not None:
                finish_backup(executor.submit(backup, run, target, args.keep, verified))
    # Read cumulative cgroup peak once more after export even if the final
    # checkpoint finished between periodic heartbeats.
    record_sample(time.monotonic(), final=True)
    print(f"Trainer exit code {child.returncode}. Local outputs are in {run}.", flush=True)
    if target is not None:
        local = candidates(run / "checkpoints")
        latest_exact = next((p for p in local if exact(p)), None)
        expected = {p for p in (local[0] if local else None, latest_exact) if p is not None}
        def published(source):
            dest = target / "checkpoints" / source.name
            try:
                return ((dest / MARKER).stat().st_mtime_ns == verified.get(dest)
                        and receipt(source) == receipt(dest))
            except (OSError, ValueError):
                return False
        if not expected or not all(published(source) for source in expected):
            print("No verified Drive copy of the latest checkpoint set. If a local checkpoint exists, "
                  "check the mounted Drive and free quota, then retry with "
                  f"scripts/backup.py sync --run {run} --backup {target}.",
                  file=sys.stderr, flush=True)
            if child.returncode == 0:
                return 2
        else:
            print("Verified Drive backup: " +
                  ", ".join(str(target / "checkpoints" / p.name) for p in sorted(expected)), flush=True)
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--backup", type=Path, help="Dedicated per-run Drive directory")
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--grace-seconds", type=float, default=600)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--lock-file", type=Path)
    parser.add_argument("--keep", type=int, default=2)
    args = parser.parse_args()
    if min(args.interval, args.grace_seconds) <= 0 or args.keep < 2:
        parser.error("interval and grace must be positive, and keep must be at least 2")
    return supervise(args)


if __name__ == "__main__":
    raise SystemExit(main())
