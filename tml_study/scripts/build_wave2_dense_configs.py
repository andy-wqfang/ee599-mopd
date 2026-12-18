#!/usr/bin/env python3
"""Add Wave 2 Dense configs (3e-7 FullFT, remote eval configs for local runs, and 1.5e-3 tails)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_wave1_configs import base_cfg, CFG_OUT


def main() -> None:
    CFG_OUT.mkdir(parents=True, exist_ok=True)
    extra = [
        ("full-C100-lr3e7-seed29", dict(lr=3e-7, param="full")),
        ("lora-mlp-r5-a32-lr1e4-seed29", dict(lr=1e-4, rank=5, alpha=32, preset="mlp")),
        ("lora-mlp-r5-a32-lr2e4-seed29", dict(lr=2e-4, rank=5, alpha=32, preset="mlp")),
        ("lora-armB-r1-a32-lr1e4-seed29", dict(lr=1e-4, rank=1, alpha=32, preset="all", arm="B")),
        ("lora-all-r16-a32-lr15e4-seed29", dict(lr=1.5e-3, rank=16, alpha=32, preset="all")),
        ("lora-all-r4-a32-lr15e4-seed29", dict(lr=1.5e-3, rank=4, alpha=32, preset="all")),
        ("lora-all-r1-a32-lr15e4-seed29", dict(lr=1.5e-3, rank=1, alpha=32, preset="all")),
    ]
    for rid, kw in extra:
        cfg = base_cfg(rid, **kw)
        (CFG_OUT / f"{rid}.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(extra)} extra Wave 2 configs into {CFG_OUT}")


if __name__ == "__main__":
    main()
