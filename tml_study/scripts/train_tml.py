#!/usr/bin/env python3
"""Run one MOPD training experiment with configurable LoRA target_modules presets.

Wraps `/root/mopd-tml/mopd-mechanistic` (`scripts.train` + `src.trainer`) without
modifying any frozen mechanistic source files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

TARGET_PRESETS = {
    "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mlp": ["gate_proj", "up_proj", "down_proj"],
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mech-root", type=Path, required=True,
                        help="Path to mopd-mechanistic directory containing src/ and scripts/")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    mech_root = args.mech_root.resolve()
    sys.path.insert(0, str(mech_root))

    raw = json.loads(args.config.read_text(encoding="utf-8"))
    preset = raw.pop("target_modules_preset", "all")
    explicit_modules = raw.pop("target_modules", None)
    if explicit_modules is not None:
        modules = list(explicit_modules)
    elif preset in TARGET_PRESETS:
        modules = list(TARGET_PRESETS[preset])
    else:
        raise ValueError(f"Unknown target_modules_preset: {preset!r}")

    import src.trainer as trainer
    from scripts.train import resolve_config

    trainer.TARGET_MODULES = modules
    config = resolve_config(raw)

    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": config["run_id"],
        "parameterization": config["parameterization"],
        "target_modules_preset": preset,
        "target_modules": modules,
        "lora_rank": config["training"]["lora_rank"],
        "lora_alpha": config["training"]["lora_alpha"],
        "lr": config["training"]["lr"],
        "arm": config["arm"],
        "seed": config["seed"],
    }
    if not args.validate_only:
        (out_dir / "tml_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps({"tml_meta": meta, "resolved_config": config}, indent=2))
        return 0

    return trainer.run(config, resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
