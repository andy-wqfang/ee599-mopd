#!/usr/bin/env python3
"""Generate Wave 1 TML Multi-LR & Layer-Placement configs targeting /root/mopd-tml on remote A100s."""
from __future__ import annotations

import json
from pathlib import Path

BASE_MODEL_ROOT = "/root/mopd-tml/mopd-mechanistic/models"
TRAIN_JSONL = "/root/mopd-tml/mopd-mechanistic/data/train.jsonl"
DEV_JSONL = "/root/mopd-tml/mopd-mechanistic/data/dev.jsonl"
UPSTREAM_ROOT = "/root/mopd-tml/vendor/open-mopd"
RUNS_ROOT = "/root/mopd-tml/runs"
CFG_OUT = Path("/home/ubuntu/ee599/mopd-tml-study/configs/wave1")


def base_cfg(run_id: str, lr: float, *, param: str = "lora", rank: int = 16, alpha: int = 32,
             preset: str = "all", arm: str = "C", seed: int = 29) -> dict:
    full = (param == "full")
    cfg = {
        "run_id": run_id,
        "arm": arm,
        "seed": seed,
        "study_label": "tml-lora-without-regret-mopd",
        "upstream_commit": "4809a96cf85a869106ff0ff3f37d0a51e12010ae",
        "model_revisions": {
            "student": "c9e7bad031667828656ead188d7e8ea162c048a4",
            "math_teacher": "5e901bb626b69d711074d2832c41ce1aa4232da8",
            "if_teacher": "8948051a805883e2db988cae4522de3c29d1d112",
        },
        "models": {
            "student": f"{BASE_MODEL_ROOT}/student",
            "math_teacher": f"{BASE_MODEL_ROOT}/math_teacher",
            "if_teacher": f"{BASE_MODEL_ROOT}/if_teacher",
        },
        "train_jsonl": TRAIN_JSONL,
        "output_dir": f"{RUNS_ROOT}/{run_id}",
        "max_rollout_batches": 8,
        "max_wall_seconds": 5400,
        "checkpoint_reserve_seconds": 300,
        "mechanisms": {
            "token_share_balancing": True,
            "gap_following": False,
            "reward_refresh": False,
        },
        "topd_alpha": None,
        "extensions": {
            "rollouts_per_prompt": 1,
            "peer_mode": "none",
            "teacher_context_only": True,
            "leave_one_out": True,
            "no_peer_fallback": "ordinary_expert_opd",
            "raw_gap_allocation_unchanged": True,
            "max_teacher_context_tokens": 8192,
            "verifier_error_abort_rate": 0.1,
            "verifier_error_min_samples": 8,
            "verifier_error_min_count": 3,
        },
        "training": {
            "rollout_batch_size": 32,
            "minibatch_size": 8,
            "ppo_epochs": 1,
            "generation_batch_size": 16,
            "max_new_tokens": {"math": 2048, "if": 1024},
            "max_prompt_tokens": 4096,
            "token_chunk": 32,
            "top_k_candidates": 16,
            "lr": lr,
            "lora_rank": rank,
            "lora_alpha": alpha,
            "lora_dropout": 0.0,
            "temperature": 0.6,
            "top_p": 0.95,
            "teacher_score_temperature": 1.0,
            "clip_ratio": 0.2,
            "grad_clip": 1.0,
            "enable_thinking": True,
            "checkpoint_every_batches": 0,
            "allow_busy_gpu": True,
            "stop_token_ids": [128012],
            "score_temperature": 0.6,
        },
        "verifier_upstream_root": UPSTREAM_ROOT,
        "peer_mode": "none",
        "parameterization": param,
        "optimizer_placement": "cpu" if full else "gpu",
        "attention_backend": "auto",
        "save_full_optimizer": False,
        "keep_last_checkpoints": 1,
        "resident_student": True if full else False,
        "reload_teachers": True if full else False,
        "freeze_embeddings": False,
        "target_modules_preset": preset,
        "fixed_probe": {
            "dev_jsonl": DEV_JSONL,
            "seed": seed,
            "batch_size": 8,
        },
    }
    return cfg


def main() -> None:
    CFG_OUT.mkdir(parents=True, exist_ok=True)
    jobs = [
        # Priority Round 1: Core peak / contrast cells across H1, H2, H3
        ("full-C100-lr1e5-seed29", dict(lr=1e-5, param="full")),
        ("lora-all-r16-a32-lr1e4-seed29", dict(lr=1e-4, rank=16, alpha=32, preset="all")),
        ("lora-all-r4-a32-lr5e5-seed29", dict(lr=5e-5, rank=4, alpha=32, preset="all")),
        ("lora-all-r1-a32-lr1e4-seed29", dict(lr=1e-4, rank=1, alpha=32, preset="all")),
        # Priority Round 2: Layer placement (H3) & high-peak sweep
        ("lora-attn-r16-a32-lr1e4-seed29", dict(lr=1e-4, rank=16, alpha=32, preset="attn")),
        ("lora-mlp-r5-a32-lr1e4-seed29", dict(lr=1e-4, rank=5, alpha=32, preset="mlp")),
        ("lora-all-r4-a32-lr2e4-seed29", dict(lr=2e-4, rank=4, alpha=32, preset="all")),
        ("lora-all-r1-a32-lr2e4-seed29", dict(lr=2e-4, rank=1, alpha=32, preset="all")),
        # Priority Round 3: Right-tail overshoot bounds & Attn curve
        ("lora-all-r16-a32-lr5e4-seed29", dict(lr=5e-4, rank=16, alpha=32, preset="all")),
        ("lora-all-r4-a32-lr5e4-seed29", dict(lr=5e-4, rank=4, alpha=32, preset="all")),
        ("lora-all-r1-a32-lr5e4-seed29", dict(lr=5e-4, rank=1, alpha=32, preset="all")),
        ("lora-attn-r16-a32-lr2e4-seed29", dict(lr=2e-4, rank=16, alpha=32, preset="attn")),
        # Priority Round 4: Core brackets across r=4, r=1, MLP, Attn
        ("lora-all-r4-a32-lr1e4-seed29", dict(lr=1e-4, rank=4, alpha=32, preset="all")),
        ("lora-all-r1-a32-lr5e5-seed29", dict(lr=5e-5, rank=1, alpha=32, preset="all")),
        ("lora-mlp-r5-a32-lr5e5-seed29", dict(lr=5e-5, rank=5, alpha=32, preset="mlp")),
        ("lora-attn-r16-a32-lr5e4-seed29", dict(lr=5e-4, rank=16, alpha=32, preset="attn")),
        # Priority Rounds 5-6: Fine brackets & left tails
        ("full-C100-lr6e6-seed29", dict(lr=6e-6, param="full")),
        ("lora-all-r16-a32-lr2e4-seed29", dict(lr=2e-4, rank=16, alpha=32, preset="all")),
        ("lora-attn-r16-a32-lr5e5-seed29", dict(lr=5e-5, rank=16, alpha=32, preset="attn")),
        ("lora-all-r4-a32-lr1e5-seed29", dict(lr=1e-5, rank=4, alpha=32, preset="all")),
        ("lora-all-r1-a32-lr1e5-seed29", dict(lr=1e-5, rank=1, alpha=32, preset="all")),
    ]
    manifest = []
    for run_id, kwargs in jobs:
        cfg = base_cfg(run_id, **kwargs)
        p = CFG_OUT / f"{run_id}.json"
        p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        manifest.append(run_id)
    (CFG_OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest)} Wave 1 configs to {CFG_OUT}")


if __name__ == "__main__":
    main()
