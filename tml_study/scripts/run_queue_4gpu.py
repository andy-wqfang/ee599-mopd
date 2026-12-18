#!/usr/bin/env python3
"""Run a list of MOPD train+eval jobs across 4 local GPUs with 1 thread per GPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time


TRAIN_PY = "/root/train-venv/bin/python"
VLLM_PY = "/root/vllm-venv/bin/python"
MECH_ROOT = Path("/root/mopd-tml/mopd-mechanistic")
UPSTREAM_ROOT = Path("/root/mopd-tml/vendor/open-mopd")
BASE_MODEL = MECH_ROOT / "models" / "student"
DEV_JSONL = MECH_ROOT / "data" / "dev.jsonl"
TRAIN_WRAPPER = Path("/root/mopd-tml/scripts/train_tml.py")
EVAL_WRAPPER = Path("/root/mopd-tml/scripts/eval_vllm_a100_30k.py")


def wait_for_gpu_idle(gpu_id: int, run_id: str) -> None:
    waited = False
    while True:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_id), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        if not out:
            if waited:
                print(f"[GPU {gpu_id}] now idle; resuming {run_id}", flush=True)
            return
        if not waited:
            print(f"[GPU {gpu_id}] busy ({out.replace(chr(10), ',')}); waiting before {run_id}", flush=True)
            waited = True
        time.sleep(10)


def active_train_pid(run_id: str) -> bool:
    proc = subprocess.run(
        ["pgrep", "-f", f"train_tml.py.*{run_id}\\.json"],
        capture_output=True, text=True,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def resolve_checkpoint(run_dir: Path) -> Path | None:
    for cand in (run_dir / "checkpoints" / "final", run_dir / "checkpoints" / "batch-00008"):
        if cand.is_dir():
            return cand
    return None


def run_one(gpu_id: int, cfg_path: Path, eval_root: Path) -> tuple[str, str, float]:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    run_id = cfg["run_id"]
    run_dir = Path(cfg["output_dir"])
    eval_dir = eval_root / run_id
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary_path = eval_dir / "summary.json"
    if summary_path.is_file() and json.loads(summary_path.read_text()).get("status") == "complete":
        print(f"[GPU {gpu_id}] SKIP already complete: {run_id}", flush=True)
        return run_id, "skipped_complete", 0.0

    wait_for_gpu_idle(gpu_id, run_id)

    t0 = time.monotonic()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["NLTK_DATA"] = "/root/.mopd-nltk-data"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"

    ckpt_dir = resolve_checkpoint(run_dir)
    status_file = run_dir / "status.json"
    already_trained = (
        status_file.is_file()
        and json.loads(status_file.read_text()).get("status") == "complete"
        and ckpt_dir is not None
    )

    if not already_trained:
        log_train = eval_dir / "train.log"
        print(f"[GPU {gpu_id}] TRAIN start: {run_id}", flush=True)
        with log_train.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                [TRAIN_PY, "-u", str(TRAIN_WRAPPER), "--config", str(cfg_path), "--mech-root", str(MECH_ROOT)],
                env=env, stdout=lf, stderr=subprocess.STDOUT, text=True,
            )
        if proc.returncode != 0:
            raise RuntimeError(f"Train failed for {run_id} (rc={proc.returncode}); see {log_train}")
        ckpt_dir = resolve_checkpoint(run_dir)

    if ckpt_dir is None:
        raise FileNotFoundError(f"Expected final or batch-00008 checkpoint missing under {run_dir / 'checkpoints'}")

    log_eval = eval_dir / "eval.log"
    print(f"[GPU {gpu_id}] EVAL start: {run_id} (ckpt={ckpt_dir.name})", flush=True)
    eval_cmd = [
        VLLM_PY, "-u", str(EVAL_WRAPPER),
        "--model-id", run_id,
        "--mech-root", str(MECH_ROOT),
        "--upstream-root", str(UPSTREAM_ROOT),
        "--data", str(DEV_JSONL),
        "--output-dir", str(eval_dir),
    ]
    if cfg["parameterization"] == "full":
        eval_cmd += ["--model", str(ckpt_dir)]
    else:
        eval_cmd += ["--model", str(BASE_MODEL), "--adapter", str(ckpt_dir)]

    with log_eval.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(eval_cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed for {run_id} (rc={proc.returncode}); see {log_eval}")

    elapsed = time.monotonic() - t0
    s = json.loads(summary_path.read_text())
    print(f"[GPU {gpu_id}] DONE {run_id} in {elapsed/60:.1f}m | Math={s['math']['correct']}/128 | "
          f"IF={s['if']['strict_correct']}/128 | Macro={s['domain_macro_acc_pct']}%", flush=True)
    return run_id, "complete", elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, default=Path("/root/mopd-tml/evals"))
    parser.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()

    run_ids = json.loads(args.manifest.read_text(encoding="utf-8"))
    q: queue.Queue[Path] = queue.Queue()
    for rid in run_ids:
        q.put(args.config_dir / f"{rid}.json")

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    errors = []

    def worker(gid: int):
        while True:
            try:
                cfg_path = q.get_nowait()
            except queue.Empty:
                return
            rid = cfg_path.stem
            try:
                if active_train_pid(rid):
                    q.put(cfg_path)
                    time.sleep(8)
                    continue
                run_one(gid, cfg_path, args.eval_root)
            except Exception as exc:
                print(f"[GPU {gid}] ERROR on {cfg_path.name}: {exc}", flush=True)
                errors.append((cfg_path.name, str(exc)))
            finally:
                q.task_done()

    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as ex:
        list(ex.map(worker, gpu_ids))

    if errors:
        print("ERRORS:", errors, file=sys.stderr)
        return 1
    print("QUEUE_ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
