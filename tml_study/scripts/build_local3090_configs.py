#!/usr/bin/env python3
"""Generate Local RTX 3090 paired training configs staging in /dev/shm."""
from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path("/home/ubuntu/ee599/mopd-tml-study/configs/local3090")


def make_local_cfg(run_id: str, *, arm: str, rank: int, alpha: int, lr: float, preset: str) -> dict:
    return {
        "run_id": run_id,
        "arm": arm,
        "seed": 29,
        "study_label": "tml-lora-without-regret-mopd-local3090",
        "upstream_commit": "4809a96cf85a869106ff0ff3f37d0a51e12010ae",
        "model_revisions": {
            "student": "c9e7bad031667828656ead188d7e8ea162c048a4",
            "math_teacher": "5e901bb626b69d711074d2832c41ce1aa4232da8",
            "if_teacher": "8948051a805883e2db988cae4522de3c29d1d112",
        },
        "models": {
            "student": "/home/ubuntu/ee599/mopd-pilot/models/student",
            "math_teacher": "/home/ubuntu/ee599/mopd-pilot/models/math_teacher",
            "if_teacher": "/home/ubuntu/ee599/mopd-pilot/models/if_teacher",
        },
        "train_jsonl": "/home/ubuntu/ee599/mopd-mechanistic/data/train.jsonl",
        "output_dir": f"/dev/shm/tml-local-runs/{run_id}",
        "max_rollout_batches": 8,
        "max_wall_seconds": 7200,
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
            "allow_busy_gpu": False,
            "stop_token_ids": [128012],
            "score_temperature": 0.6,
        },
        "verifier_upstream_root": "/home/ubuntu/ee599/mopd-experiments/vendor/open-mopd",
        "peer_mode": "none",
        "parameterization": "lora",
        "optimizer_placement": "gpu",
        "attention_backend": "auto",
        "save_full_optimizer": False,
        "keep_last_checkpoints": 1,
        "resident_student": False,
        "reload_teachers": False,
        "freeze_embeddings": False,
        "target_modules_preset": preset,
        "fixed_probe": {
            "dev_jsonl": "/home/ubuntu/ee599/mopd-mechanistic/data/dev.jsonl",
            "seed": 29,
            "batch_size": 8,
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfgs = [
        ("lora-mlp-r5-a32-lr1e4-seed29", dict(arm="C", rank=5, alpha=32, lr=1e-4, preset="mlp")),
        ("lora-mlp-r5-a32-lr2e4-seed29", dict(arm="C", rank=5, alpha=32, lr=2e-4, preset="mlp")),
        ("lora-armB-r1-a32-lr1e4-seed29", dict(arm="B", rank=1, alpha=32, lr=1e-4, preset="all")),
    ]
    for rid, kw in cfgs:
        (OUT_DIR / f"{rid}.json").write_text(json.dumps(make_local_cfg(rid, **kw), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(cfgs)} local 3090 configs to {OUT_DIR}")


if __name__ == "__main__":
    main()
