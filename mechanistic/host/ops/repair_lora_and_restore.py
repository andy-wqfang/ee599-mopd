"""Repair optional TorchAO interference, smoke-test BF16 LoRA, restore Stage 1 inputs."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path("/content/mopd-mechanistic")
FAILED_JOB = "stage1b-pilot-lora-c000-seed29"
ATTEMPT = "7fe629203f8d4171959c1793e45aebc4"
FAILED = ROOT / "stage1/pilot/prefill/lora-c000-seed29"
ARCHIVED = ROOT / "stage1/failed-attempts" / f"lora-c000-{ATTEMPT}"
RECEIPT = ROOT / "environment-repair-receipt.json"
DELTA = Path("/content/study1b-C000-seed29-full.delta.gz")
DELTA_SHA = "9f52d3fef9b62ed9a814fa0ff7d2e26b239b26bf59f2a05eaa8100e4b06b636b"

SMOKE = """
import importlib.util
import json
from pathlib import Path

import torch
from scripts.probe_control_tokens import load_model, load_tokenizer

if importlib.util.find_spec("torchao") is not None:
    raise RuntimeError("TorchAO is still importable in a fresh process")
base = Path("models/student")
tokenizer = load_tokenizer(base)
student = load_model(base, tokenizer, Path("artifacts/lora-C000-seed29"))
weight = student.get_input_embeddings().weight
if weight.device.type != "cuda" or weight.dtype != torch.bfloat16:
    raise RuntimeError("Base weights are not on GPU in BF16")
if not any("lora_" in name for name, _ in student.named_parameters()):
    raise RuntimeError("No LoRA weights were attached")
ids = tokenizer.encode("Synthetic BF16 adapter smoke check.", add_special_tokens=False)
with torch.inference_mode():
    logits = student(input_ids=torch.tensor([ids], device=weight.device), use_cache=False,
                     logits_to_keep=1).logits
    if not bool(torch.isfinite(logits).all()) or logits.shape[:2] != (1, 1):
        raise RuntimeError("Smoke forward did not return finite one-position logits")
print(json.dumps({"smoke_only_no_science": True, "device": str(weight.device),
                  "base_dtype": str(weight.dtype), "logits_shape": list(logits.shape),
                  "finite": True}), flush=True)
"""


def versions():
    results = {}
    for name in ("torch", "torchao", "peft", "transformers", "accelerate", "safetensors"):
        try:
            results[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            results[name] = None
    return results


def file_info(path):
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Expected a regular file: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def atomic_json(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def inspect_failure(directory):
    if directory.resolve() != directory or not directory.is_dir():
        raise ValueError(f"Missing or unsafe Stage 1B failure directory {directory}")
    forbidden = {"raw_responses.jsonl", "scored_responses.jsonl", "summary.json"}
    if any(path.exists() or path.is_symlink() for path in (directory / name for name in forbidden)):
        raise ValueError("Stage 1B has scientific outputs, so refusing to archive it as a pre-inference failure")
    control = directory / "control" / FAILED_JOB
    receipt_path = control / "receipt.json"
    log_path = control / "remotejob.log"
    files = {str(path.relative_to(directory)): file_info(path)
             for path in [directory / "manifest.json", receipt_path, log_path]}
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("job_id") != FAILED_JOB or receipt.get("attempt") != ATTEMPT
            or receipt.get("phase") != "finished" or type(receipt.get("returncode")) is not int
            or receipt["returncode"] != 1 or receipt.get("stop_reason") is not None):
        raise ValueError("Expected the exact failed pre-inference Stage 1B attempt receipt")
    traceback = log_path.read_text(errors="replace")
    if not all(text in traceback for text in ("incompatible version of torchao", "0.10.0", "0.16.0")):
        raise ValueError("Expected the exact TorchAO incompatibility traceback")
    return {"job_id": FAILED_JOB, "attempt": ATTEMPT, "original_returncode": 1, "files": files}


def run_child(phase, argv):
    path = ROOT / f"lora-repair-{phase}.log"
    done = threading.Event()
    start = time.monotonic()

    def heartbeat():
        while not done.wait(15):
            print(json.dumps({"phase": phase, "elapsed_seconds": round(time.monotonic() - start)}), flush=True)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        print(json.dumps({"starting_phase": phase, "log": path.name}), flush=True)
        with path.open("wb", buffering=0) as log:
            proc = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    env=os.environ | {"PYTHONUNBUFFERED": "1"}, stdin=subprocess.DEVNULL)
            with proc.stdout:
                for line in proc.stdout:
                    log.write(line)
                    print(line.decode(errors="replace"), end="", flush=True)
            code = proc.wait()
        if code != 0:
            raise RuntimeError(f"{phase} failed with code {code}, see {path}")
        return file_info(path)
    finally:
        done.set()
        thread.join()


def main():
    if FAILED.exists() and ARCHIVED.exists():
        raise FileExistsError("Archived failure and canonical retry directory both exist")
    prior_directory = ARCHIVED if ARCHIVED.exists() else FAILED
    evidence = inspect_failure(prior_directory)
    before = versions()
    receipt = {"schema_version": 1, "reason": "Preinstalled TorchAO 0.10.0 blocks plain BF16 LoRA in PEFT 0.21.2. "
               "This experiment does not use TorchAO quantization.",
               "before_versions": before, "failed_attempt": evidence, "status": "started",
               "requires_no_parent_cuda_import": True}
    atomic_json(RECEIPT, receipt)
    try:
        if before["torchao"] is not None and (before["torchao"], before["peft"]) != ("0.10.0", "0.21.2"):
            raise RuntimeError("Installed TorchAO/PEFT versions differ from the observed incompatibility")
        receipt["pip_uninstall_log"] = run_child("pip-uninstall",
                                                  [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])
        after = versions()
        receipt["after_versions"] = after
        if after != (before | {"torchao": None}):
            raise RuntimeError("Expected only TorchAO to be removed")
        atomic_json(RECEIPT, receipt)
        receipt["smoke_log"] = run_child("synthetic-forward", [sys.executable, "-u", "-c", SMOKE])
        receipt["stage1_asset_restore_log"] = run_child(
            "full-c000-restore", [sys.executable, "-u", "scripts/stage1_prepare_artifacts.py",
                                  "--full-delta", str(DELTA)])
        stage1_path = ROOT / "stage1-preparation-receipt.json"
        stage1 = json.loads(stage1_path.read_text())
        if (stage1["full_archive"]["sha256"] != DELTA_SHA or not stage1["full_C000"]["files"]
                or not (ROOT / "models/full-C000").is_dir()):
            raise RuntimeError("Full C000 restore receipt did not verify the pinned uploaded delta")
        receipt["stage1_preparation_receipt"] = file_info(stage1_path)

        # Recheck after the smoke and restore. Never touch a retry's scientific outputs.
        if inspect_failure(prior_directory) != evidence:
            raise RuntimeError("Original failed attempt evidence changed during repair")
        if prior_directory == FAILED:
            if ARCHIVED.parent.resolve() != ARCHIVED.parent or ARCHIVED.exists():
                raise FileExistsError(f"Unsafe or occupied archive destination: {ARCHIVED}")
            ARCHIVED.parent.mkdir(parents=True, exist_ok=True)
            FAILED.rename(ARCHIVED)
        if FAILED.exists() or inspect_failure(ARCHIVED) != evidence:
            raise RuntimeError("Failed-attempt archive verification failed")
        receipt.update(status="ready_for_intentional_retry", preserved_failure_dir=str(ARCHIVED),
                       canonical_retry_dir=str(FAILED), full_C000_ready=True)
        atomic_json(RECEIPT, receipt)
        print(json.dumps({"ready": True, "receipt": str(RECEIPT), "failed_attempt_preserved": str(ARCHIVED)}),
              flush=True)
    except BaseException as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
        receipt.setdefault("after_versions", versions())
        atomic_json(RECEIPT, receipt)
        raise


if __name__ == "__main__":
    main()
