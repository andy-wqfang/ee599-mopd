#!/usr/bin/env python3
"""Preview the frozen 16+16 dev-probe manifest without loading model weights."""

import argparse
import json
from pathlib import Path

from train import resolve_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True,
                        help="Training config with fixed_probe.dev_jsonl (relative to the runtime root)")
    args = parser.parse_args()
    config = resolve_config(json.loads(args.config.read_text()))
    if config["fixed_probe"] is None:
        parser.error("Training config needs a fixed_probe section")

    from transformers import AutoTokenizer
    from src.checkpoint import sha256_file
    from src.fixed_probe import CONTROLS, KL_DEFINITION, PREFIX, FixedPosition2Probe
    from src.trainer import PromptSchedule, teacher_mapping

    tokenizer = AutoTokenizer.from_pretrained(config["models"]["student"], local_files_only=True)
    schedule = PromptSchedule(Path(config["train_jsonl"]), config["seed"])
    probe = FixedPosition2Probe.prepare(config, schedule, tokenizer, config["training"])
    print(json.dumps({"dev_sha256": sha256_file(Path(config["fixed_probe"]["dev_jsonl"])),
                      "sampling_seed": config["fixed_probe"]["seed"],
                      "prefix_token_ids": PREFIX, "control_token_ids": CONTROLS,
                      "kl_definition": KL_DEFINITION, "teacher_mapping": teacher_mapping(config["arm"]),
                      "rows": probe.manifest()}, indent=2))


if __name__ == "__main__":
    main()
