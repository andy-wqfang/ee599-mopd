#!/usr/bin/env python3
"""Run 4-GPU parallel A100 30k-Math + 1k-IF evaluations on a named wave of saved checkpoints."""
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


VLLM_PY = "/root/vllm-venv/bin/python"
MECH_ROOT = Path("/root/mopd-tml/mopd-mechanistic")
UPSTREAM_ROOT = Path("/root/mopd-tml/vendor/open-mopd")
DEV_JSONL = MECH_ROOT / "data" / "dev.jsonl"
EVAL_WRAPPER = Path("/root/mopd-tml/scripts/eval_vllm_a100_30k.py")
BASE_STUDENT = Path("/dev/shm/models/student")

WAVE_SPECS = {
    "0a": [
        ("MixSFT", BASE_STUDENT, None),
        ("RL-Math", Path("/dev/shm/models/math_teacher"), None),
        ("RL-IF", Path("/dev/shm/models/if_teacher"), None),
        ("full-C100-lr3e6-seed29", Path("/dev/shm/restored/full-C100-lr3e6-seed29"), None),
    ],
    "0b": [
        ("full-C100-lr1e6-seed29", Path("/dev/shm/restored/full-C100-lr1e6-seed29"), None),
        ("full-A100-lr3e6-seed29", Path("/dev/shm/restored/full-A100-lr3e6-seed29"), None),
        ("full-B100-lr3e6-seed29", Path("/dev/shm/restored/full-B100-lr3e6-seed29"), None),
        ("lora-C100-lr1e5-seed29", BASE_STUDENT, Path("/dev/shm/restored/lora-C100-lr1e5-seed29")),
        ("lora-C100-lr5e5-seed29", BASE_STUDENT, Path("/root/mopd-tml/checkpoints_raw/lora-C100-lr5e5-seed29")),
        ("lora-C100-r4-lr5e5-seed29", BASE_STUDENT, Path("/root/mopd-tml/checkpoints_raw/lora-C100-r4-lr5e5-seed29")),
        ("lora-C100-r4-lr15e5-seed29", BASE_STUDENT, Path("/root/mopd-tml/checkpoints_raw/lora-C100-r4-lr15e5-seed29")),
        ("lora-B100-r4-lr5e5-seed29", BASE_STUDENT, Path("/root/mopd-tml/checkpoints_raw/lora-B100-r4-lr5e5-seed29")),
    ],
}


def run_eval_item(gpu_id: int, spec: tuple[str, Path, Path | None], eval_root: Path):
    model_id, model_dir, adapter_dir = spec
    out_dir = eval_root / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.is_file() and json.loads(summary_path.read_text()).get("status") == "complete":
        print(f"[GPU {gpu_id}] SKIP already complete: {model_id}", flush=True)
        return

    t0 = time.monotonic()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["NLTK_DATA"] = "/root/.mopd-nltk-data"
    env["TOKENIZERS_PARALLELISM"] = "false"

    cmd = [
        VLLM_PY, "-u", str(EVAL_WRAPPER),
        "--model-id", model_id,
        "--model", str(model_dir),
        "--mech-root", str(MECH_ROOT),
        "--upstream-root", str(UPSTREAM_ROOT),
        "--data", str(DEV_JSONL),
        "--output-dir", str(out_dir),
    ]
    if adapter_dir is not None:
        cmd += ["--adapter", str(adapter_dir)]

    log_path = out_dir / "eval.log"
    print(f"[GPU {gpu_id}] EVAL start: {model_id}", flush=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Eval failed for {model_id} (rc={proc.returncode}); see {log_path}")

    s = json.loads(summary_path.read_text())
    print(f"[GPU {gpu_id}] DONE {model_id} in {time.monotonic()-t0:.1f}s | "
          f"Math={s['math']['correct']}/128 (trunc={s['math']['tokencap']}) | "
          f"IF={s['if']['strict_correct']}/128 | Macro={s['domain_macro_acc_pct']}%", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", choices=sorted(WAVE_SPECS), required=True)
    parser.add_argument("--eval-root", type=Path, default=Path("/root/mopd-tml/evals"))
    parser.add_argument("--gpus", default="0,1,2,3")
    args = parser.parse_args()

    q: queue.Queue = queue.Queue()
    for spec in WAVE_SPECS[args.wave]:
        q.put(spec)
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    errors = []

    def worker(gid: int):
        while True:
            try:
                spec = q.get_nowait()
            except queue.Empty:
                return
            try:
                run_eval_item(gid, spec, args.eval_root)
            except Exception as exc:
                print(f"[GPU {gid}] ERROR on {spec[0]}: {exc}", flush=True)
                errors.append((spec[0], str(exc)))
            finally:
                q.task_done()

    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as ex:
        list(ex.map(worker, gpu_ids))
    if errors:
        print("ERRORS:", errors, file=sys.stderr)
        return 1
    print(f"WAVE_{args.wave.upper()}_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
