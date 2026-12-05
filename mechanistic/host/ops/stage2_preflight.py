"""Snapshot A100 40 GiB pilot prerequisites in an idle runtime, without model loads."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path("/content/mopd-mechanistic")
CONFIG = "configs/stage2-a10040-cpu/pilot-full-C100-lr1e6-seed29-b2.json"
ROSTER = "configs/stage2-a10040-cpu/pilot-roster.json"
GIB = 2**30


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cpu_topology():
    try:
        affinity_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity_count = None
    topology = {"os_cpu_count": os.cpu_count(), "process_cpu_affinity_count": affinity_count}
    code = (
        "import json, torch; "
        "print(json.dumps({'torch_num_threads': torch.get_num_threads(), "
        "'torch_num_interop_threads': torch.get_num_interop_threads()}))"
    )
    try:
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                                text=True, check=False, timeout=40)
        if result.returncode:
            topology["torch_thread_probe_error"] = f"Child exited {result.returncode}: {result.stderr.strip()}"
        else:
            topology.update(json.loads(result.stdout))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        topology["torch_thread_probe_error"] = f"{type(error).__name__}: {error}"
    return topology


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    from monitor import memory, nvidia
    from run_supervised import memory_cgroup_paths, memory_cgroup_snapshot
    from train import resolve_config

    scope = [CONFIG, ROSTER, "scripts/run_supervised.py", "scripts/preflight.py",
             "scripts/train.py", "scripts/pack_run.py", "scripts/delta.py", "src/trainer.py",
             "src/full_optimizer.py", "src/fixed_probe.py", "configs/model-lock.json",
             "data/train.jsonl", "data/dev.jsonl"]
    digests = {path: sha256(ROOT / path) for path in scope}
    roster = json.loads((ROOT / ROSTER).read_text())["runs"]
    if len(roster) != 1 or roster[0]["sha256"] != digests[CONFIG]:
        raise ValueError("Stage 2 pilot config does not match transferred roster digest")
    config = resolve_config(json.loads((ROOT / CONFIG).read_text()))
    if (config["run_id"] != roster[0]["run_id"] or config["optimizer_placement"] != "cpu"
            or config["parameterization"] != "full" or not config["resident_student"]
            or not config["reload_teachers"] or config["save_full_optimizer"]
            or config["max_rollout_batches"] != 2):
        raise ValueError("Unexpected A100 40 GiB Stage 2 pilot settings")
    groups = memory_cgroup_snapshot(memory_cgroup_paths())
    limits = [row["max_bytes"] for row in groups.values() if type(row["max_bytes"]) is int]
    mem = memory()
    gpu = nvidia(["name", "memory.total", "memory.free", "driver_version"])
    procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits"], check=False, capture_output=True, text=True, timeout=10)
    cmd = [sys.executable, "scripts/preflight.py", "--root", str(ROOT), "--require-gpu",
           "--min-vram-gib", "22", "--min-available-ram-gib", "55", "--min-disk-gib", "40"]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False, timeout=90)
    try:
        native = json.loads(result.stdout)
    except ValueError:
        native = {"raw_stdout": result.stdout}
    errors = []
    if result.returncode:
        errors.append(f"Native BF16/support preflight failed: rc={result.returncode}")
    if procs.returncode or procs.stdout.strip():
        errors.append("GPU compute context is not known idle")
    if limits and min(limits) < 48 * GIB:
        errors.append("Visible cgroup hard memory limit is below 48 GiB for CPU optimizer fallback")
    if not groups:
        errors.append("No cgroup memory telemetry found, review actual host limits before launching")
    receipt = {"epoch_seconds": time.time(), "config": CONFIG, "sha256": digests,
               "run_id": config["run_id"], "resolved_timing": {key: config[key] for key in
                   ("max_rollout_batches", "max_wall_seconds", "checkpoint_reserve_seconds", "optimizer_updates_per_rollout")},
               "host_ram_gib": mem, "cpu_topology": cpu_topology(), "cgroup_memory": groups,
               "minimum_visible_cgroup_limit_bytes": min(limits, default=None),
               "cgroup_memory_after_native_check": memory_cgroup_snapshot(memory_cgroup_paths()),
               "disk_free_bytes": shutil.disk_usage(ROOT).free, "nvidia_smi": gpu,
               "gpu_compute_processes": procs.stdout.strip(), "gpu_compute_probe_stderr": procs.stderr.strip(),
               "native_preflight": native, "native_preflight_stderr": result.stderr, "failures": errors}
    path = ROOT / "stage2-preflight.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    temp.replace(path)
    print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
    if errors:
        raise RuntimeError("Stage 2 preflight not cleared: " + "; ".join(errors))


if __name__ == "__main__":
    main()
