#!/usr/bin/env python3
"""Prepare, preflight, or explicitly run the matched full Stage 1B queue on local CUDA."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid

WORK = Path(__file__).resolve().parent.parent
ROOT = WORK / "mopd-mechanistic"
PYTHON = WORK / "mopd-experiments/.venv/bin/python"
STUDENT = WORK / "mopd-pilot/models/student"
LORA = WORK / "radeon-session-dec04/recovery/lora-seed29-cuda/lora-C000-seed29/checkpoints/final"
DELTA_LOG = WORK / "radeon-session-dec04/archives/study1b-C000-seed29-full.delta.gz.verify.log"
DELTA_LOG_SHA = "6e7ca7bc1817c70396eb881bfb53fb56a3ea27339d227dd59660008eeed91837"
VENDOR = WORK / "mopd-experiments/vendor"
NLTK = WORK.parent / ".mopd-nltk-data"
DEFAULT_FULL = ROOT / "models/full-C000-local"
DEFAULT_QUEUE = ROOT / "host-logs/stage1b-local-3090-queue.json"
DEFAULT_STATE = ROOT / "host-logs/local-controller"
GIB = 2**30

sys.path.insert(0, str(ROOT))
from host.remote_job import run_remote, write_json


def read(path):
    return json.loads(path.read_text())


def file_info(path):
    with path.open("rb") as stream:
        return {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                "bytes": os.fstat(stream.fileno()).st_size}


def make_queue(full):
    rows = read(ROOT / "host/queues/stage1b-full.json")
    model_map = {"models/student": str(STUDENT), "models/full-C000": str(full),
                 "artifacts/lora-C000-seed29": str(LORA), "vendor/open-mopd": str(VENDOR / "open-mopd"),
                 "NLTK_DATA=/content/mopd-mechanistic/.cache/nltk_data": f"NLTK_DATA={NLTK}",
                 "python": str(PYTHON)}
    for item in rows:
        out = ROOT / "stage1/local-rtx3090/full/prefill" / Path(item["run_dir"]).name
        model_map[item["run_dir"]] = str(out)
        item["cwd"] = str(ROOT)
        item["run_dir"] = str(out)
        item["argv"] = [model_map.get(arg, arg) for arg in item["argv"]]
        if item["argv"][0] != "env":
            raise ValueError("Pinned Stage 1B job no longer sets its verifier environment")
        item["argv"].insert(1, "PYTHONDONTWRITEBYTECODE=1")
    return rows


def require_idle_gpu():
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    if busy:
        raise RuntimeError(f"Local GPU is not idle: {busy}")


def disk_check(root):
    value = shutil.disk_usage(root).free
    if value < 4 * GIB:
        raise OSError(f"Stage 1B requires at least a 4 GiB disk reserve: {value} bytes available")
    return value


def preflight(full, queue):
    base = read(ROOT / "configs/model-lock.json")["student"]
    pinned = {**base["metadata"], **base["weights"]}
    for name, expected in pinned.items():
        if file_info(STUDENT / name) != expected:
            raise ValueError(f"MixSFT base identity mismatch: {name}")
    assets = read(ROOT / "stage1-artifact-manifest.json")
    lora_manifest = {}
    for name, expected in assets.items():
        if Path(name).parent.name == "lora-C000-seed29":
            leaf = Path(name).name
            if file_info(LORA / leaf) != expected:
                raise ValueError(f"LoRA artifact mismatch: {leaf}")
            lora_manifest[leaf] = expected
    if len(lora_manifest) != 3:
        raise ValueError("Missing pinned historical LoRA artifact entries")
    if file_info(DELTA_LOG)["sha256"] != DELTA_LOG_SHA:
        raise ValueError("Historical Full C000 verification log changed")
    full_manifest = {}
    for line in DELTA_LOG.read_text().splitlines():
        match = re.fullmatch(r"verified ([A-Za-z0-9_.-]+) \((\d+) bytes, sha256 ([0-9a-f]{64})\)", line)
        if match:
            name, size, digest = match.groups()
            full_manifest[name] = {"bytes": int(size), "sha256": digest}
    if len(full_manifest) != 7 or not full.is_dir() or set(full_manifest) != {p.name for p in full.iterdir()}:
        raise ValueError(f"Missing or incomplete restored Full C000 at {full}; restore only after disk approval")
    for name, expected in full_manifest.items():
        if file_info(full / name) != expected:
            raise ValueError(f"Restored Full C000 differs from historical verification: {name}")
    screen = ROOT / "data/screen.jsonl"
    expected = read(ROOT / "data/manifest.json")["files"]["screen.jsonl"]
    actual = file_info(screen)
    if any(actual[key] != expected[key] for key in ("bytes", "sha256")):
        raise ValueError("Screen dataset differs from pinned source")
    require_idle_gpu()
    nv = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                                  "--format=csv,noheader,nounits"], text=True).strip()
    if "RTX 3090" not in nv:
        raise RuntimeError(f"Expected pinned local RTX 3090, found {nv}")
    with tempfile.TemporaryDirectory(prefix="stage1b-local-preflight-", dir="/tmp") as temp:
        cmd = [str(PYTHON), "scripts/prepare_vendor.py", "--check-only", "--vendor-root", str(VENDOR),
               "--nltk-data", str(NLTK)]
        subprocess.run(cmd, cwd=ROOT, check=True, env=os.environ | {"NLTK_DATA": str(NLTK),
                       "PYTHONDONTWRITEBYTECODE": "1"})
        cmd = [str(PYTHON), "scripts/evaluate_domains.py", "--model", str(STUDENT),
               "--tokenizer", str(STUDENT), "--data", "data/screen.jsonl", "--output", temp,
               "--upstream-root", str(VENDOR / "open-mopd"), "--samples-per-prompt", "1", "--preflight-only"]
        subprocess.run(cmd, cwd=ROOT, check=True, env=os.environ | {"NLTK_DATA": str(NLTK),
                       "PYTHONDONTWRITEBYTECODE": "1"})
        verifier = read(Path(temp) / "preflight.json")
    probe = """import importlib.metadata as md, json, torch
from pathlib import Path
from scripts.probe_control_tokens import load_tokenizer
import sys
tokenizer=load_tokenizer(Path(sys.argv[1]))
native=torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
assert native and 'RTX 3090' in torch.cuda.get_device_name(0)
try:
    optional=md.version('torchao')
except md.PackageNotFoundError:
    optional=None
if optional is not None:
    from packaging.version import Version
    assert Version(optional)>=Version('0.16.0'), 'Optional TorchAO is incompatible with PEFT'
print(json.dumps({'torch':torch.__version__, 'transformers':md.version('transformers'),
 'peft':md.version('peft'), 'torchao':optional, 'gpu':torch.cuda.get_device_name(0), 
 'cuda':torch.version.cuda, 'bf16':native, 'tokenizer_vocab':len(tokenizer.get_vocab())}))"""
    runtime = json.loads(subprocess.check_output([str(PYTHON), "-c", probe, str(STUDENT)], cwd=ROOT,
                                                env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}))
    return {"status": "verified", "backend": "local-cuda", "hostname": socket.gethostname(),
            "utc_epoch": time.time(), "disk_free_bytes": disk_check(ROOT), "nvidia_smi": nv, "runtime": runtime,
            "queue": queue, "screen": actual, "models": {"student": pinned, "lora_C000": lora_manifest,
                                                          "full_C000": full_manifest},
            "verifier_preflight": verifier}


def reconcile(state, job):
    entry = read(state / "ledger.json")
    if (entry["job"] != job or entry["backend"] != "local-cuda"
            or entry["hostname"] != socket.gethostname()):
        raise RuntimeError(f"Local job claim does not match queue or host: {job['job_id']}")
    local_control = Path(job["run_dir"]) / "control" / job["job_id"]
    receipt = read(local_control / "receipt.json")
    if receipt["attempt"] != entry["attempt"] or receipt["job_id"] != job["job_id"]:
        raise RuntimeError("Local receipt does not match its claim")
    write_json(state / "receipt.json", receipt)
    entry.update(state="success" if receipt["returncode"] == 0 and not receipt["error"]
                 and not receipt["stop_reason"] else "failed", reconciled_at=time.time())
    write_json(state / "ledger.json", entry)
    if entry["state"] != "success":
        raise RuntimeError(f"Local job failed; preserving its run and claim: {job['job_id']}")
    supported = {item["path"]: item["bytes"] for item in receipt["metadata"]}
    for name in job["metadata"]:
        src = Path(job["run_dir"]) / name
        if name not in supported or src.stat().st_size != supported[name]:
            raise RuntimeError(f"Local result missing indexed metadata: {name}")
        target = state / "metadata" / name
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    with src.open("rb") as source:
                        shutil.copyfileobj(source, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                    if file_info(src) != file_info(temp):
                        raise RuntimeError(f"Local metadata changed during copy: {name}")
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
        if file_info(src) != file_info(target):
            raise RuntimeError(f"Local metadata copy checksum mismatch: {name}")


def run_jobs(rows, state_dir, inventory):
    for job in rows:
        state = state_dir / job["job_id"]
        state.mkdir(exist_ok=True)
        ledger = state / "ledger.json"
        if not ledger.exists():
            disk_check(ROOT)
            require_idle_gpu()
            if Path(job["run_dir"]).exists():
                raise FileExistsError(f"Local scientific output path already exists: {job['run_dir']}")
            attempt = uuid.uuid4().hex
            write_json(ledger, {"job": job, "backend": "local-cuda", "hostname": inventory["hostname"],
                                "attempt": attempt, "state": "launch_attempted", "claimed_at": time.time()})
            run_remote(job | {"attempt": attempt, "grace_seconds": 180})
        reconcile(state, job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "run"))
    parser.add_argument("--full-model", type=Path, default=DEFAULT_FULL)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE)
    args = parser.parse_args()
    queue = make_queue(args.full_model.resolve())
    if args.action == "prepare":
        with args.queue.open("x") as stream:
            json.dump(queue, stream, indent=2)
            stream.write("\n")
        return
    if read(args.queue) != queue:
        raise ValueError("Actual local queue differs from the canonical translated Stage 1B queue")
    args.state_dir.mkdir(parents=True, exist_ok=True)
    with (args.state_dir / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inventory = preflight(args.full_model.resolve(), queue)
        write_json(args.state_dir / "preflight.json", inventory)
        print(json.dumps({key: inventory[key] for key in ("status", "backend", "hostname", "runtime")}), flush=True)
        if args.action == "run":
            run_jobs(queue, args.state_dir, inventory)


if __name__ == "__main__":
    main()
