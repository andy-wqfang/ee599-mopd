#!/usr/bin/env python3
"""Materialize a run template with absolute, portable runtime paths."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import tempfile

from train import resolve_config

ROOT = Path(__file__).resolve().parents[1]
RUNS = ("smoke", "full-C000-seed29", "full-C100-seed29",
        "lora-C000-seed29", "lora-C100-seed29")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--models-root", type=Path, default=Path("/content/ee599/models"))
    parser.add_argument("--runs-root", type=Path, default=Path("/content/ee599/runs"))
    parser.add_argument("--vendor-root", type=Path, default=ROOT / "vendor")
    parser.add_argument("--max-wall-seconds", type=int, help="Wall budget for this invocation")
    parser.add_argument("--checkpoint-reserve-seconds", type=int, help="Reserve part of the invocation for checkpointing")
    args = parser.parse_args()
    raw = json.loads((ROOT / "configs" / f"{args.run}.json").read_text())
    lock = json.loads((ROOT / "configs/model-lock.json").read_text())
    if raw["model_revisions"] != {name: spec["revision"] for name, spec in lock.items()}:
        parser.error("template model revisions do not match the model lock")
    train_data = ROOT / raw["train_jsonl"]
    data_lock = json.loads((ROOT / "data/manifest.json").read_text())
    with train_data.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    if digest != data_lock["files"][train_data.name]["sha256"]:
        parser.error("training data does not match the packaged data manifest")
    runs_root = args.runs_root.expanduser().resolve()
    models_root = args.models_root.expanduser().resolve()
    raw.update(models={name: str(models_root / name) for name in lock},
               train_jsonl=str(train_data),
               output_dir=str(runs_root / args.run),
               verifier_upstream_root=str(args.vendor_root.expanduser().resolve() / "open-mopd"))
    if args.max_wall_seconds is not None:
        raw["max_wall_seconds"] = args.max_wall_seconds
    if args.checkpoint_reserve_seconds is not None:
        raw["checkpoint_reserve_seconds"] = args.checkpoint_reserve_seconds
    output = runs_root / "configs" / f"{args.run}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    config = resolve_config(raw)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
