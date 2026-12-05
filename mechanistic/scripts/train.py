#!/usr/bin/env python3
"""Run one explicitly configured sequential GPU distillation experiment.

--validate-only checks the portable configuration without loading torch/models.
Training is a two-domain, single-GPU adaptation, not a reproduction of published
three-domain benchmark numbers. Scientific evaluation is a separate command.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def resolve_config(raw: dict) -> dict:
    config = dict(raw)
    config.setdefault("parameterization", "lora")
    config.setdefault("optimizer_placement", "cpu" if config["parameterization"] == "full" else "gpu")
    config.setdefault("attention_backend", "auto")
    config.setdefault("save_full_optimizer", False)
    config.setdefault("freeze_embeddings", False)
    if type(config["freeze_embeddings"]) is not bool:
        raise ValueError("freeze_embeddings must be boolean")
    if config["freeze_embeddings"] and config["parameterization"] != "full":
        raise ValueError("freeze_embeddings applies only to full training")
    probe = config.setdefault("fixed_probe", None)
    if probe is not None:
        if not isinstance(probe, dict) or set(probe) - {"dev_jsonl", "seed", "batch_size"}:
            raise ValueError("fixed_probe expects dev_jsonl, seed and batch_size")
        probe = {"seed": 29, "batch_size": 8, **probe}
        if not isinstance(probe.get("dev_jsonl"), str) or not probe["dev_jsonl"]:
            raise ValueError("fixed_probe.dev_jsonl must be a nonempty path")
        if type(probe["seed"]) is not int or type(probe["batch_size"]) is not int or not 1 <= probe["batch_size"] <= 32:
            raise ValueError("fixed_probe requires integer seed and batch_size in 1..32")
        config["fixed_probe"] = probe
    config.setdefault("keep_last_checkpoints", 0)
    if type(config["keep_last_checkpoints"]) is not int or config["keep_last_checkpoints"] < 0:
        raise ValueError("keep_last_checkpoints must be a nonnegative integer")
    if config["parameterization"] not in {"lora", "full"}:
        raise ValueError("parameterization must be lora or full")
    if config["optimizer_placement"] not in {"cpu", "gpu"}:
        raise ValueError("optimizer_placement must be cpu or gpu")
    if config["parameterization"] == "lora" and config["optimizer_placement"] != "gpu":
        raise ValueError("LoRA uses the original GPU optimizer")
    if config["attention_backend"] not in {"auto", "flash", "efficient", "math"}:
        raise ValueError("Unsupported attention_backend")
    if not isinstance(config["save_full_optimizer"], bool):
        raise ValueError("save_full_optimizer must be boolean")
    cpu_full = config["parameterization"] == "full" and config["optimizer_placement"] == "cpu"
    config.setdefault("reload_teachers", cpu_full)
    config.setdefault("resident_student", cpu_full)
    if not all(isinstance(config[key], bool) for key in ("reload_teachers", "resident_student")):
        raise ValueError("reload_teachers and resident_student must be boolean")
    for field in ("run_id", "output_dir", "train_jsonl", "arm", "seed", "max_rollout_batches", "max_wall_seconds"):
        if field not in config:
            raise ValueError(f"Missing required field: {field}")
    if config["arm"] not in ("A", "B", "C"):
        raise ValueError("arm must be A, B, or C")
    for field in ("run_id", "output_dir", "train_jsonl"):
        if not isinstance(config[field], str) or not config[field]:
            raise ValueError(f"{field} must be a nonempty string")
    for field in ("seed", "max_rollout_batches"):
        if isinstance(config[field], bool) or not isinstance(config[field], int):
            raise ValueError(f"{field} must be an integer")
    if config["max_rollout_batches"] < 1:
        raise ValueError("max_rollout_batches must be positive")
    if not math.isfinite(float(config["max_wall_seconds"])) or config["max_wall_seconds"] <= 0:
        raise ValueError("max_wall_seconds must be positive and finite")
    model_root = ROOT / "models"
    models = {name: f"{model_root}/{name}" for name in ("student", "math_teacher", "if_teacher")}
    models.update(config.get("models", {}))
    if set(models) != {"student", "math_teacher", "if_teacher"} or not all(
        isinstance(path, str) and path for path in models.values()
    ):
        raise ValueError("models must define exactly student/math_teacher/if_teacher local paths")
    config["models"] = models
    settings = {
        "rollout_batch_size": 8, "minibatch_size": 2, "ppo_epochs": 1,
        "generation_batch_size": 4, "max_new_tokens": {"math": 1024, "if": 512},
        "max_prompt_tokens": 2048, "token_chunk": 128, "top_k_candidates": 16,
        "lr": 1e-5, "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.0,
        "temperature": 0.6, "top_p": 0.95,
        "teacher_score_temperature": 1.0,
        "clip_ratio": 0.2, "grad_clip": 1.0, "enable_thinking": True,
        "checkpoint_every_batches": 0, "allow_busy_gpu": False, "stop_token_ids": None,
    }
    overrides = dict(config.get("training", {}))
    if "generation_microbatch_size" in overrides:
        if "generation_batch_size" in overrides and overrides["generation_batch_size"] != overrides["generation_microbatch_size"]:
            raise ValueError("Conflicting generation batch-size aliases")
        overrides["generation_batch_size"] = overrides.pop("generation_microbatch_size")
    unknown = set(overrides) - (set(settings) | {"score_temperature"})
    if unknown:
        raise ValueError(f"Unknown training fields: {sorted(unknown)}")
    settings.update(overrides)
    # Upstream actor old/current scores use rollout temperature; reference
    # teacher temperature is a separate setting, whose source default is 1.
    settings.setdefault("score_temperature", settings["temperature"])
    # Also accept the explicitly advertised top-level checkpoint interval.
    if "checkpoint_every_batches" in config:
        settings["checkpoint_every_batches"] = config["checkpoint_every_batches"]
    for field in ("rollout_batch_size", "minibatch_size", "ppo_epochs", "generation_batch_size",
                  "max_prompt_tokens", "token_chunk", "top_k_candidates", "lora_rank", "lora_alpha"):
        if isinstance(settings[field], bool) or not isinstance(settings[field], int) or settings[field] < 1:
            raise ValueError(f"training.{field} must be a positive integer")
    if settings["rollout_batch_size"] % settings["minibatch_size"]:
        raise ValueError("rollout_batch_size must be divisible by minibatch_size")
    if settings["rollout_batch_size"] % 2 or settings["minibatch_size"] % 2:
        raise ValueError("rollout and optimizer minibatches must each contain equal math/IF counts")
    if settings["minibatch_size"] > settings["rollout_batch_size"]:
        raise ValueError("minibatch_size cannot exceed rollout_batch_size")
    if isinstance(settings["checkpoint_every_batches"], bool) or not isinstance(
        settings["checkpoint_every_batches"], int
    ) or settings["checkpoint_every_batches"] < 0:
        raise ValueError("checkpoint_every_batches must be nonnegative")
    if set(settings["max_new_tokens"]) != {"math", "if"}:
        raise ValueError("max_new_tokens must define math and if")
    for domain, cap in settings["max_new_tokens"].items():
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError(f"max_new_tokens.{domain} must be positive integer")
    for field in ("lr", "temperature", "score_temperature", "teacher_score_temperature", "grad_clip"):
        if not math.isfinite(float(settings[field])) or settings[field] <= 0:
            raise ValueError(f"training.{field} must be positive and finite")
    if not 0 < settings["top_p"] <= 1 or not 0 < settings["clip_ratio"] < 1:
        raise ValueError("Need 0 < top_p <= 1 and 0 < clip_ratio < 1")
    if settings["lora_dropout"] != 0.0:
        raise ValueError("This controlled trainer requires lora_dropout=0")
    if settings["stop_token_ids"] is not None and (
        not isinstance(settings["stop_token_ids"], list) or not settings["stop_token_ids"]
        or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in settings["stop_token_ids"])
    ):
        raise ValueError("stop_token_ids must be null or a nonempty integer list")
    config["training"] = settings
    mechanisms = {"token_share_balancing": False, "gap_following": False, "reward_refresh": False}
    mechanisms.update(config.get("mechanisms", {}))
    if set(mechanisms) != {"token_share_balancing", "gap_following", "reward_refresh"}:
        raise ValueError("Unknown mechanism field")
    if not all(isinstance(value, bool) for value in mechanisms.values()):
        raise ValueError("Mechanism switches must be boolean")
    config["mechanisms"] = mechanisms
    alpha = config.get("topd_alpha")
    if alpha is not None and (isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not 0 < alpha <= 1):
        raise ValueError("topd_alpha must be null or satisfy 0 < alpha <= 1")
    config["topd_alpha"] = alpha
    extensions = dict(config.get("extensions", {}))
    known_extensions = {"rollouts_per_prompt", "peer_mode", "teacher_context_only", "leave_one_out",
                        "no_peer_fallback", "raw_gap_allocation_unchanged", "max_teacher_context_tokens",
                        "verifier_error_abort_rate", "verifier_error_min_samples", "verifier_error_min_count"}
    if set(extensions) - known_extensions:
        raise ValueError(f"Unknown extension fields: {sorted(set(extensions) - known_extensions)}")
    group_size = extensions.get("rollouts_per_prompt", config.get("rollouts_per_prompt", 1))
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("rollouts_per_prompt must be a positive integer")
    if settings["rollout_batch_size"] % (2 * group_size):
        raise ValueError("rollout_batch_size must be divisible by 2*rollouts_per_prompt")
    if "rollouts_per_prompt" in config and config["rollouts_per_prompt"] != group_size:
        raise ValueError("Conflicting rollout-group-size settings")
    peer_mode = extensions.get("peer_mode", config.get("peer_mode", "none"))
    if "peer_mode" in config and config["peer_mode"] != peer_mode:
        raise ValueError("Conflicting peer modes")
    if peer_mode not in {"none", "success_only", "success_failure"}:
        raise ValueError("Unknown peer_mode")
    if peer_mode != "none" and group_size < 2:
        raise ValueError("Peer conditioning requires multiple responses per prompt")
    for field in ("teacher_context_only", "leave_one_out", "raw_gap_allocation_unchanged"):
        if field in extensions and extensions[field] is not True:
            raise ValueError(f"Unsupported extension convention: {field} must be true")
    if extensions.get("no_peer_fallback", "ordinary_expert_opd") != "ordinary_expert_opd":
        raise ValueError("Unsupported peer fallback")
    extensions.setdefault("max_teacher_context_tokens", 8192)
    extensions.setdefault("verifier_error_abort_rate", 0.10)
    extensions.setdefault("verifier_error_min_samples", 8)
    extensions.setdefault("verifier_error_min_count", 3)
    for field in ("max_teacher_context_tokens", "verifier_error_min_samples", "verifier_error_min_count"):
        if isinstance(extensions[field], bool) or not isinstance(extensions[field], int) or extensions[field] < 1:
            raise ValueError(f"extensions.{field} must be a positive integer")
    if not 0 <= extensions["verifier_error_abort_rate"] <= 1:
        raise ValueError("verifier_error_abort_rate must be in [0,1]")
    extensions["rollouts_per_prompt"] = group_size
    extensions["peer_mode"] = peer_mode
    config["extensions"] = extensions
    config["peer_mode"] = peer_mode
    if group_size > 1:
        config.setdefault("verifier_upstream_root", str(ROOT / "vendor" / "open-mopd"))
    reserve = config.get("checkpoint_reserve_seconds", min(600.0, config["max_wall_seconds"] * 0.1))
    if not 0 < reserve < config["max_wall_seconds"]:
        raise ValueError("checkpoint_reserve_seconds must be positive and below max_wall_seconds")
    config["checkpoint_reserve_seconds"] = float(reserve)
    config["schema_version"] = 1
    config["optimizer_updates_per_rollout"] = (
        settings["rollout_batch_size"] // settings["minibatch_size"] * settings["ppo_epochs"]
    )
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the latest committed batch in this config's output_dir")
    args = parser.parse_args()
    config = resolve_config(json.loads(args.config.read_text(encoding="utf-8")))
    if args.resume and config["parameterization"] == "full" and not config["save_full_optimizer"]:
        parser.error("Exact full-model resume requires save_full_optimizer=true from the first batch")
    if args.validate_only:
        print(json.dumps(config, indent=2, allow_nan=False))
        return 0
    from src.trainer import run
    return run(config, resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
