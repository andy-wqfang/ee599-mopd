#!/usr/bin/env python3
"""Generate portable Stage-2 configs. Run train.py from the repository root."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from train import ROOT, resolve_config

PRIMARY = [
    ("full", False, "000", "1e6", 1e-6, "H1 unweighted trust-region baseline"),
    ("full", False, "100", "1e6", 1e-6, "H1 balanced trust-region baseline"),
    ("full", False, "100", "3e6", 3e-6, "H1/H2 stability threshold control"),
    ("full", True, "100", "3e6", 3e-6, "H2 tied-head insulation pair at 3e-6"),
    ("full", True, "100", "1e5", 1e-5, "H2 tied-head insulation pair at 1e-5"),
    ("full", False, "100", "1e5", 1e-5, "H2 added same-backend high-LR causal control"),
    ("full", False, "101", "1e6", 1e-6, "H3 full-model reward refresh"),
    ("lora", False, "000", "1e5", 1e-5, "Same-backend LoRA unweighted control"),
    ("lora", False, "100", "1e5", 1e-5, "Same-backend LoRA balanced control"),
    ("lora", False, "100", "5e5", 5e-5, "Higher-LR LoRA for empirical step-KL comparison"),
]
MECHANISMS = ("token_share_balancing", "gap_following", "reward_refresh")


def make_primary(profile, wall_seconds):
    configs = []
    for scope, freeze, sgr, lr_tag, lr, purpose in PRIMARY:
        config = json.loads((ROOT / "configs" / f"{scope}-C100-seed29.json").read_text())
        run_id = f"{scope}{'-freezeemb' if freeze else ''}-C{sgr}-lr{lr_tag}-seed29"
        placement = "cpu" if scope == "full" and profile == "cpu-fallback" else "gpu"
        exact = scope == "full" and profile == "cuda-exact"
        config.update(run_id=run_id, output_dir=f"runs/{run_id}",
                      study_label="control-token-interference-stage2", status="planned",
                      max_wall_seconds=wall_seconds,
                      checkpoint_reserve_seconds=min(480, wall_seconds * 0.1),
                      optimizer_placement=placement, attention_backend="auto",
                      resident_student=True, reload_teachers=profile == "cpu-fallback",
                      save_full_optimizer=exact, keep_last_checkpoints=1,
                      freeze_embeddings=freeze,
                      fixed_probe={"dev_jsonl": "data/dev.jsonl", "seed": 29, "batch_size": 8},
                      mechanisms=dict(zip(MECHANISMS, [bit == "1" for bit in sgr], strict=True)))
        config["training"].update(lr=lr, checkpoint_every_batches=1 if exact or scope == "lora" else 0)
        config.pop("allocator_environment", None)
        resolve_config(config)
        configs.append((config, purpose))
    return configs


def make_controls(winner, path):
    winner = resolve_config(winner)
    if winner["arm"] != "C" or winner["max_rollout_batches"] != 8 or winner["seed"] != 29:
        raise ValueError("Provide the complete Seed-29 eight-batch Arm-C winning recipe")
    if winner["study_label"] != "control-token-interference-stage2":
        raise ValueError("Provide a winner from the Stage-2 roster")
    sgr = "".join(str(int(winner["mechanisms"][name])) for name in MECHANISMS)
    configs = []
    for arm in ("A", "B"):
        config = deepcopy(winner)
        config["arm"] = arm
        config["run_id"] = winner["run_id"].replace(f"-C{sgr}-", f"-{arm}{sgr}-", 1)
        config["output_dir"] = str(Path(winner["output_dir"]).with_name(config["run_id"]))
        config["matched_arm_c"] = {"run_id": winner["run_id"],
                                   "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        configs.append((config, f"H3 matched {arm}-arm control"))
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", choices=["cuda", "cuda-exact", "cpu-fallback"], default="cuda")
    parser.add_argument("--wall-seconds", type=int, default=7200)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--winner-config", type=Path, help="Generate only the matched single-teacher controls")
    modes.add_argument("--pilot", action="store_true", help="Generate only the two-batch balanced full pilot")
    args = parser.parse_args()
    if args.wall_seconds < 60:
        parser.error("--wall-seconds must be at least 60")
    name = "roster.json"
    if args.winner_config is not None:
        roster = make_controls(json.loads(args.winner_config.read_text()), args.winner_config)
        name = "controls-roster.json"
    else:
        roster = make_primary(args.profile, args.wall_seconds)
        if args.pilot:
            if args.profile == "cuda-exact":
                parser.error("The hardware pilot is weights-only")
            config = deepcopy(roster[1][0])
            run_id = "pilot-" + config["run_id"] + "-b2"
            config.update(run_id=run_id, output_dir=f"runs/{run_id}", max_rollout_batches=2)
            roster = [(config, "Two-batch hardware, memory, timing, and artifact pilot")]
            name = "pilot-roster.json"
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for priority, (config, purpose) in enumerate(roster, 1):
        path = args.output / (config["run_id"] + ".json")
        digest = write_new_or_identical(path, config)
        manifest.append({"priority": priority, "run_id": config["run_id"], "config": path.name,
                         "sha256": digest, "purpose": purpose})
    write_new_or_identical(args.output / name, {"runs": manifest})


def write_new_or_identical(path, value):
    payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different configuration {path}")
    else:
        path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


if __name__ == "__main__":
    main()
