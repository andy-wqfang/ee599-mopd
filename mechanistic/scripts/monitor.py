"""Show training and local resource progress without importing CUDA libraries."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time

GIB = 1024**3


def nvidia(fields):
    try:
        cmd = ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
        return [row.strip().split(", ") for row in subprocess.check_output(
            cmd, text=True, stderr=subprocess.DEVNULL, timeout=5).splitlines()]
    except (OSError, subprocess.SubprocessError):
        return []


def memory():
    fields = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable"}:
                fields[key] = round(int(value.strip().split()[0]) * 1024 / GIB, 1)
    except OSError:
        pass
    return fields


def status(run):
    try:
        return json.loads((run / "status.json").read_text())
    except (OSError, ValueError):
        return {}


def snapshot(run):
    info = status(run)
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training": {k: info[k] for k in (
            "state", "status", "phase", "completed_rollout_batches", "optimizer_steps",
            "generated_tokens", "latest_checkpoint", "partial_batch"
        ) if k in info},
        "host_ram_gib": memory(),
        "local_disk_free_gib": round(shutil.disk_usage(run.parent).free / GIB, 1),
        "gpu_name_used_mib_total_mib_util_pct": nvidia(
            ["name", "memory.used", "memory.total", "utilization.gpu"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    try:
        while True:
            print(json.dumps(snapshot(args.run)), flush=True)
            if not args.watch:
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
