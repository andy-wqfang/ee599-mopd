"""Run one explicit Colab queue from tmux with account CU and exit-receipt gates."""
import argparse
from contextlib import suppress
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import threading
import time
import uuid


DEFAULT_METADATA = ["resolved_config.json", "summary.json", "training.jsonl", "status.json",
                    "manifest.json", "fixed_probe_manifest.json", "preflight.json",
                    "probe_metrics.jsonl", "report.json"]
WRAPPER = Path(__file__).with_name("remote_job.py")
MAX_METADATA_BYTES = 9_900_000


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def validate_job(job):
    if not isinstance(job, dict):
        raise ValueError("Each job must be an object")
    required, optional = {"job_id", "argv", "cwd", "run_dir"}, {"expected_cost_cu", "metadata"}
    if not required <= job.keys() or job.keys() - required - optional:
        raise ValueError("Jobs need job_id, argv, cwd and run_dir, with optional expected_cost_cu/metadata")
    if not isinstance(job["job_id"], str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}", job["job_id"]):
        raise ValueError("Invalid job_id")
    for name in ("cwd", "run_dir"):
        value = job[name]
        if (not isinstance(value, str) or not value.startswith("/content/") or
                ".." in PurePosixPath(value).parts or value == "/content/"):
            raise ValueError(f"{name} must be an absolute /content path")
    argv = job["argv"]
    if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) and "\0" not in arg for arg in argv) or not argv[0]:
        raise ValueError("argv must be a nonempty array of strings")
    cost = job.get("expected_cost_cu", 0)
    if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
        raise ValueError("expected_cost_cu must be finite and nonnegative")
    metadata = job.get("metadata", DEFAULT_METADATA)
    if (not isinstance(metadata, list) or len(metadata) > 50 or not all(isinstance(name, str) and
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,99}\.(?:json|jsonl|csv|tsv|txt|md)", name)
            for name in metadata) or len(metadata) != len(set(metadata))):
        raise ValueError("metadata must be unique, plain metadata filenames relative to run_dir")
    return dict(job, expected_cost_cu=cost, metadata=metadata)


@dataclass(frozen=True)
class Usage:
    balance: float
    rate: float
    assignments: int


class AccountBudget:
    """Persist a conservative balance independently of delayed provider billing."""
    def __init__(self, path):
        self.path = path
        self.record = read_json(path)
        if path.exists():
            required = ("estimated_balance", "observed_rate", "observed_at")
            if (not isinstance(self.record, dict) or any(
                    type(self.record.get(key)) not in (int, float)
                    or not math.isfinite(self.record[key]) for key in required)
                    or self.record["observed_rate"] < 0):
                raise ValueError(f"Invalid CU budget ledger: {path}")

    def estimate(self, now=None):
        if self.record is None:
            return None
        now = time.time() if now is None else now
        elapsed = max(0, now - self.record["observed_at"])
        return self.record["estimated_balance"] - self.record["observed_rate"] * elapsed / 3600

    def observe(self, usage, now=None):
        now = time.time() if now is None else now
        projected = self.estimate(now)
        balance = usage.balance if projected is None else min(usage.balance, projected)
        self.record = {"estimated_balance": balance, "reported_balance": usage.balance,
                       "observed_rate": usage.rate,
                       "observed_at": max(now, self.record["observed_at"] if self.record else now)}
        atomic_json(self.path, self.record)
        return Usage(balance, usage.rate, usage.assignments)


def parse_usage(output):
    patterns = (r"^Current balance: (\d+(?:\.\d+)?) compute units\s*$",
                r"^Usage rate: (\d+(?:\.\d+)?)/hr\s*$",
                r"^Active assignments: (\d+)\s*$")
    matches = [re.search(pattern, output, re.MULTILINE) for pattern in patterns]
    if not all(matches):
        raise ValueError("Cannot parse Colab account usage")
    balance, rate, assignments = [match.group(1) for match in matches]
    result = Usage(float(balance), float(rate), int(assignments))
    if not all(math.isfinite(number) for number in (result.balance, result.rate)):
        raise ValueError("Non-finite Colab account usage")
    return result


def stop_floor(usage, reserve, poll_seconds, grace_seconds):
    # Account rate includes idle allocations. Leave room for one poll and graceful shutdown.
    return reserve + max(1.0, usage.rate * (poll_seconds + grace_seconds + 30) / 3600)


def can_start(usage, cost, reserve, poll_seconds, grace_seconds):
    return usage.balance > stop_floor(usage, reserve, poll_seconds, grace_seconds) + cost


def classify_receipt(receipt, job_id, attempt):
    if (not isinstance(receipt, dict) or receipt.get("phase") != "finished"
            or receipt.get("job_id") != job_id or receipt.get("attempt") != attempt):
        return "uncertain"
    if receipt.get("stop_reason"):
        return "stopped"
    if receipt.get("error"):
        return "failed"
    rc = receipt.get("returncode")
    if type(rc) is not int:
        return "uncertain"
    return "success" if rc == 0 else "failed"


class Colab:
    def __init__(self, session):
        self.session = session

    def command(self, *args):
        return ["colab", "--auth", "adc", *args]

    def exec_command(self, source):
        return self.command("exec", "-s", self.session, "--timeout", "600", "-f", str(source))

    def request(self, *args):
        try:
            return subprocess.run(self.command(*args), text=True, capture_output=True,
                                  timeout=14, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None

    def usage(self):
        result = self.request("usage")
        if result is None or result.returncode != 0:
            return None
        try:
            return parse_usage(result.stdout)
        except ValueError:
            return None

    def download(self, remote, local, cap):
        temporary = local.with_name(local.name + ".download")
        with suppress(FileNotFoundError):
            temporary.unlink()
        result = self.request("download", "-s", self.session, remote.lstrip("/"), str(temporary))
        if result is not None and result.returncode == 0 and temporary.is_file() and temporary.stat().st_size <= cap:
            temporary.replace(local)
            return True
        with suppress(FileNotFoundError):
            temporary.unlink()
        return False

    def upload(self, local, remote):
        result = self.request("upload", "-s", self.session, str(local), remote.lstrip("/"))
        return result is not None and result.returncode == 0


def note(message):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, flush=True)


class Active:
    def __init__(self, cli, job, local, args, usage, budget=None):
        self.cli, self.job, self.local, self.args = cli, job, local, args
        self.remote = f'{job["run_dir"].rstrip("/")}/control/{job["job_id"]}'
        self.last_usage = usage
        self.last_usage_time = time.monotonic() if usage else None
        self.stop_sent = False
        self.budget = budget

    def control_file(self, name):
        local = self.local / name
        if self.cli.download(f"{self.remote}/{name}", local, 65_536):
            return read_json(local)
        return None

    def valid_state(self, state):
        return (isinstance(state, dict) and state.get("job_id") == self.job["job_id"]
                and state.get("attempt") == self.job["attempt"])

    def poll(self):
        usage = self.cli.usage()
        now = time.monotonic()
        if usage:
            self.last_usage, self.last_usage_time = usage, now
            atomic_json(self.local / "usage.json", vars(usage) | {"observed_at": time.time()})
            estimate = self.budget.observe(usage).balance if self.budget else usage.balance
            note(f"Account {usage.balance:.2f} CU reported, {estimate:.2f} CU estimated, "
                 f"{usage.rate:.2f} CU/hr, {usage.assignments} assignments")
        if self.last_usage is None:
            reason = "CU telemetry missing"
        else:
            projected = (self.budget.estimate() if self.budget else
                         self.last_usage.balance - self.last_usage.rate * (now - self.last_usage_time) / 3600)
            floor = stop_floor(self.last_usage, self.args.reserve_cu,
                               self.args.poll_seconds, self.args.grace_seconds)
            if projected <= floor:
                reason = f"projected balance {projected:.2f} CU reached {floor:.2f} CU stop threshold"
            elif usage is None and now - self.last_usage_time > 2 * self.args.poll_seconds:
                reason = "CU telemetry unavailable for two polling intervals"
            else:
                reason = None
        status = self.control_file("status.json")
        if self.valid_state(status):
            note(f'{self.job["job_id"]} {status.get("phase")} elapsed={status.get("elapsed_seconds")}s')
        if reason and not self.stop_sent and self.valid_state(status) and status.get("phase") != "finished":
            stop = self.local / "STOP"
            stop.write_text(reason + "\n", encoding="utf-8")
            self.stop_sent = self.cli.upload(stop, f"{self.remote}/STOP")
            note("Scoped STOP uploaded: " + reason if self.stop_sent else "Scoped STOP upload did not complete")

    def receive(self):
        return self.control_file("receipt.json")

    def reconcile(self):
        # While a matching heartbeat remains fresh, keep monitoring without executing any code.
        stale = max(95, self.args.poll_seconds * 2 + 30)
        for delay in (0, 2, 5):
            if delay:
                time.sleep(delay)
            receipt = self.receive()
            if classify_receipt(receipt, self.job["job_id"], self.job["attempt"]) != "uncertain":
                return receipt
        while True:
            status = self.control_file("status.json")
            timestamp = status.get("updated_at") if self.valid_state(status) else None
            if (type(timestamp) not in (int, float) or not math.isfinite(timestamp)
                    or abs(time.time() - timestamp) > stale or status.get("phase") == "finished"):
                return self.receive()
            self.poll()
            time.sleep(self.args.poll_seconds)
            receipt = self.receive()
            if classify_receipt(receipt, self.job["job_id"], self.job["attempt"]) != "uncertain":
                return receipt

    def export_metadata(self, receipt):
        remaining = MAX_METADATA_BYTES
        allowed = set(self.job["metadata"])
        metadata = receipt.get("metadata", [])
        if not isinstance(metadata, list):
            note(f'{self.job["job_id"]}: invalid metadata list in receipt')
            return
        for item in metadata:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str) or item["path"] not in allowed:
                continue
            name, size = item["path"], item.get("bytes")
            allowed.remove(name)
            if type(size) is not int or not 0 <= size <= remaining:
                note(f'{self.job["job_id"]}: metadata skipped (invalid size or aggregate cap): {name}')
                continue
            remaining -= size
            folder = self.local / "metadata"
            folder.mkdir(exist_ok=True)
            destination = folder / name
            if exact_file_size(destination, size):
                continue
            partial = folder / f".{name}.partial"
            remote = f'{self.job["run_dir"].rstrip("/")}/{name}'
            for attempt in range(1, 4):
                with suppress(FileNotFoundError):
                    partial.unlink()
                if self.cli.download(remote, partial, size) and exact_file_size(partial, size):
                    partial.replace(destination)
                    break
                with suppress(FileNotFoundError):
                    partial.unlink()
                if attempt < 3:
                    time.sleep(1)
            else:
                note(f'{self.job["job_id"]}: metadata not retrieved at expected size '
                     f'after 3 attempts: {name} ({size} bytes)')


def exact_file_size(path, size):
    try:
        return not path.is_symlink() and path.is_file() and path.stat().st_size == size
    except OSError:
        return False


def launch(active, wrapper):
    done = threading.Event()

    def monitoring():
        while not done.wait(active.args.poll_seconds):
            try:
                active.poll()
            except Exception as exc:
                note(f"Monitor error: {type(exc).__name__}")

    poller = threading.Thread(target=monitoring, name="colab-account-monitor", daemon=True)
    poller.start()
    try:
        with (active.local / "colab.log").open("ab", buffering=0) as log:
            with subprocess.Popen(active.cli.exec_command(wrapper), stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  env=os.environ | {"PYTHONUNBUFFERED": "1"}) as stream:
                while chunk := stream.stdout.read1(65_536):
                    log.write(chunk)
                    print(chunk.decode(errors="replace"), end="", flush=True)
                note(f"Colab exec client exited with code {stream.wait()}")
    except OSError as exc:
        note(f"Colab exec did not complete: {type(exc).__name__}")
    finally:
        done.set()
        poller.join()


def run_queue(cli, jobs, state_dir, args):
    with (state_dir / "controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            note("Another controller is already using this state directory")
            return 2
        try:
            budget = AccountBudget(state_dir / "account-budget.json")
        except ValueError as exc:
            note(str(exc))
            return 2
        for job in jobs:
            local = state_dir / job["job_id"]
            ledger = local / "ledger.json"
            record = read_json(ledger)
            if ledger.exists():
                if not isinstance(record, dict) or record.get("job") != job or record.get("session") != cli.session:
                    note(f"{job['job_id']}: malformed ledger or job/session changed; launch refused")
                    return 2
                attempt = record.get("attempt")
                if not isinstance(attempt, str) or not re.fullmatch(r"[0-9a-f]{32}", attempt):
                    note(f"{job['job_id']}: malformed ledger attempt; launch refused")
                    return 2
                existing = read_json(local / "receipt.json")
                if classify_receipt(existing, job["job_id"], attempt) == "success":
                    note(f"{job['job_id']}: already completed")
                    Active(cli, job | {"attempt": attempt}, local, args, None, budget).export_metadata(existing)
                    continue
                current = cli.usage()
                active = Active(cli, job | {"attempt": attempt}, local, args,
                                budget.observe(current) if current else None, budget)
                note(f"{job['job_id']}: reconciling without a new launch")
            else:
                current = cli.usage()
                usage = budget.observe(current) if current else None
                if usage is None or not can_start(usage, job["expected_cost_cu"], args.reserve_cu,
                                                   args.poll_seconds, args.grace_seconds):
                    note(f"{job['job_id']}: blocked by account CU gate ({usage})")
                    return 2
                local.mkdir(exist_ok=True)
                attempt = uuid.uuid4().hex
                record = {"job": job, "session": cli.session, "attempt": attempt, "state": "launch_attempted"}
                active = Active(cli, job | {"attempt": attempt}, local, args, usage, budget)
                with tempfile.TemporaryDirectory(prefix="ee599-colab-job-") as temp:
                    source = Path(temp) / "job.py"
                    payload = active.job | {"grace_seconds": args.grace_seconds}
                    source.write_text(WRAPPER.read_text() + f"\nrun_remote({payload!r})\n", encoding="utf-8")
                    # Write-ahead ledger. A crash immediately afterward cannot cause re-execution.
                    atomic_json(ledger, record)
                    launch(active, source)
            receipt = active.reconcile()
            outcome = classify_receipt(receipt, job["job_id"], attempt)
            atomic_json(ledger, record | {"state": outcome, "reconciled_at": time.time()})
            note(f"{job['job_id']}: {outcome}")
            if outcome != "uncertain":
                active.export_metadata(receipt)
            if outcome != "success":
                return 2
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", required=True, type=Path)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--session", default="ee599-gpu")
    parser.add_argument("--reserve-cu", default=20, type=float)
    parser.add_argument("--poll-seconds", default=60, type=float)
    parser.add_argument("--grace-seconds", default=180, type=float)
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in
               (args.reserve_cu, args.poll_seconds, args.grace_seconds)):
        parser.error("reserve, poll interval and grace must be positive and finite")
    raw = read_json(args.queue)
    if not isinstance(raw, list) or not raw:
        parser.error("queue must be a nonempty JSON array")
    try:
        jobs = [validate_job(job) for job in raw]
    except ValueError as exc:
        parser.error(str(exc))
    if len({job["job_id"] for job in jobs}) != len(jobs):
        parser.error("job_id must be unique within the queue")
    args.state_dir.mkdir(parents=True, exist_ok=True)
    return run_queue(Colab(args.session), jobs, args.state_dir, args)


if __name__ == "__main__":
    raise SystemExit(main())
