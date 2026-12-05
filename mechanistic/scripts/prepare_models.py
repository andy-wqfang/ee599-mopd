#!/usr/bin/env python3
"""Download and verify the frozen model snapshots used by the seed-29 runs."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_LOCK = ROOT / "configs/model-lock.json"


def check_model(directory: Path, spec: dict) -> None:
    files = {**spec["metadata"], **spec["weights"]}
    for filename, identity in files.items():
        path = directory / filename
        if not path.is_file() or path.stat().st_size != identity["bytes"]:
            raise ValueError(f"Missing or wrong size: {path}")
        with path.open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != identity["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {path}")
    if len(spec["weights"]) > 1:
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        if set(index["weight_map"].values()) != set(spec["weights"]):
            raise ValueError(f"Unexpected shard index in {directory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=Path("/content/ee599/models"))
    parser.add_argument("--check-only", action="store_true", help="Verify existing files without contacting Hugging Face")
    args = parser.parse_args()
    models_root = args.models_root.expanduser().resolve()
    specs = json.loads(MODEL_LOCK.read_text())
    for name, spec in specs.items():
        directory = models_root / name
        if not args.check_only:
            from huggingface_hub import snapshot_download
            patterns = [*spec["metadata"], *spec["weights"]]
            print(f"Fetching {name} at {spec['revision']} into {directory}", flush=True)
            snapshot_download(repo_id=spec["repo_id"], revision=spec["revision"],
                              local_dir=directory, allow_patterns=patterns, max_workers=2)
        check_model(directory, spec)
        print(f"Verified {name} at {directory}", flush=True)


if __name__ == "__main__":
    main()
