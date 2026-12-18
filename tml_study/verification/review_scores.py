#!/usr/bin/env python3
"""Audit the 41 EE599 saved evaluations without inference or checkpoint changes.

From the project root, run
    mopd-experiments/.venv/bin/python -B mopd-review/review_scores.py --output-dir /tmp/review

Requires the original project tree, the project Python dependencies, and NLTK
punkt_tab resources in NLTK_DATA or ~/.mopd-nltk-data. Input files are read
only. Set --output-dir to a directory for the audit CSVs.

Math uses archived labels. Explicit errors and hidden timeout failures are
unscored and yield lower and upper bounds. IF uses fresh scores from the local
repository verifier. The paired intervals resample paired dev prompts within
each domain at fixed checkpoints. They omit training and LR selection variance.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from collections import Counter
import numpy as np

ROOT = Path.cwd()
STUDY = ROOT / "mopd-tml-study"
MECH = ROOT / "mopd-mechanistic"
DATA = MECH / "data/dev.jsonl"
EVALS = STUDY / "results/evals"
sys.path[:0] = [str(MECH), str(STUDY / "scripts")]
os.environ.setdefault("NLTK_DATA", str(Path.home() / ".mopd-nltk-data"))
from src.verifiers import Verifier
from analyze_tml_study import paired_bootstrap, paired_macro_bootstrap

VALID = {"pass", "fail"}
BASE = "MixSFT"
FULL = "full-C100-lr3e6-seed29"
R1 = "lora-all-r1-a32-lr5e5-seed29"
R4 = "lora-all-r4-a32-lr1e4-seed29"
R16 = "lora-all-r16-a32-lr1e4-seed29"
MLP = "lora-mlp-r5-a32-lr2e4-seed29"
ATTN = "lora-attn-r16-a32-lr2e4-seed29"

# Descriptive comparisons at fixed configurations, including selected grid maxima.
PAIRS = [
    (MLP, ATTN), (R4, ATTN), (MLP, R4), (MLP, FULL), (ATTN, FULL),
    (R1, FULL), (R4, FULL), (R16, FULL), (R4, R1), (R1, R16),
    (R1, BASE), (R4, BASE), (FULL, BASE), ("RL-Math", BASE), ("RL-IF", BASE),
    (R1, "lora-armA-r1-a32-lr5e5-seed29"), (R1, "lora-armB-r1-a32-lr5e5-seed29"),
    (R1, "lora-all-r1-a32-lr1e5-seed29"), (R4, "lora-all-r4-a32-lr1e5-seed29"),
    (R16, "lora-C100-lr1e5-seed29"), (FULL, "full-C100-lr1e6-seed29"),
    (R16, "lora-C100-lr5e5-seed29"), (R1, "lora-all-r1-a32-lr1e4-seed29"),
    (R4, "lora-all-r4-a32-lr5e5-seed29"),
    (ATTN, "lora-attn-r16-a32-lr1e4-seed29"),
    (MLP, "lora-mlp-r5-a32-lr1e4-seed29"),
    ("lora-all-r4-a32-lr5e5-seed29", "lora-C100-r4-lr5e5-seed29"),
    (FULL, "full-A100-lr3e6-seed29"), (FULL, "full-B100-lr3e6-seed29"),
    (FULL, "RL-Math"), (FULL, "RL-IF"),
    (R4, "lora-all-r4-a32-lr2e4-seed29"),
    (MLP, "lora-all-r4-a32-lr2e4-seed29"),
]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def row_hash(row):
    canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha(canonical.encode("utf-8"))


def save(output, name, rows):
    with (output / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def changes(old, new):
    return sum(a != b for a, b in zip(old, new, strict=True))


def audit(mid, info, dev, dev_hash, row_hashes, verifier, corrections):
    folder = EVALS / mid
    archived = json.loads((folder / "summary.json").read_text())
    path = folder / "responses.jsonl.gz"
    check(archived["model_id"] == mid and archived["data_sha256"] == dev_hash,
          f"Wrong model or dataset in {mid}")
    check(sha(path.read_bytes()) == archived["responses_gz_sha256"], f"Hash mismatch in {mid}")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        responses = list(map(json.loads, handle))
    check(len(responses) == len(dev) and {r["id"] for r in responses} == set(dev), f"IDs in {mid}")
    responses.sort(key=lambda r: r["id"])
    math, inst = [], []
    math_issues = []
    n = Counter()
    for r in responses:
        key = r["id"]
        check(r["row_sha256"] == row_hashes[key] and r["domain"] == dev[key]["domain"],
              f"Prompt mismatch in {mid}, {key}")
        old = r["verification"]
        old_status = old["status"]
        reason = old.get("reason") or ""
        if r["domain"] == "math":
            check(r["max_new_tokens"] == 30000, f"Math cap in {mid}")
            if old_status not in VALID or reason.startswith("verifier_timeout_or_fatal:"):
                kind = reason.split(":")[0] if old_status not in VALID else reason
                math_issues.append(f"{key} ({kind})")
                math.append(None)
            else:
                math.append(int(old_status == "pass"))
            n["math_pass_eos"] += bool(r["hit_eos"]) and old_status == "pass"
            n["math_cap"] += bool(r["hit_token_cap"])
            n["math_pass_at_cap"] += bool(r["hit_token_cap"]) and old_status == "pass"
            n["math_pass_closed"] += "</think>" in r["checker_response"] and old_status == "pass"
            continue
        check(r["max_new_tokens"] == 1024, f"IF cap in {mid}")
        n["if_open"] += "<think>" in r["checker_response"]
        n["if_close"] += "</think>" in r["checker_response"]
        new = verifier.verify(dev[key], r["checker_response"]).to_dict()
        check(new["status"] in VALID, f"Could not verify {mid}, {key}, {new['reason']}")
        if old_status not in VALID:
            n["if_errors"] += 1
            corrections.append(dict(
                model_id=mid, prompt_id=key, original_status=old_status,
                reason="Missing NLTK punkt_tab" if "punkt_tab" in reason else reason[:100],
                rescored_status=new["status"], format_ok=int(new["details"]["think_format_ok"]),
                content_ok=int(new["details"]["content_ok"]),
                constraints_pass=sum(new["constraint_results"]),
                constraints_total=len(new["constraint_results"])))
        else:
            n["if_label_changes"] += new["status"] != old_status
            n["if_check_changes"] += changes(old["constraint_results"], new["constraint_results"])
        inst.append(int(new["status"] == "pass"))
        n["if_archive"] += old_status == "pass"
        n["if_content"] += new["details"]["content_ok"]
        n["if_format"] += new["details"]["think_format_ok"]
        n["if_constraints"] += sum(new["constraint_results"])
        n["if_total"] += len(new["constraint_results"])
    m, i = sum(x == 1 for x in math), sum(inst)
    u = len(math_issues)
    check(len(math) == len(inst) == 128 and n["if_total"] == 296, f"Denominators in {mid}")
    check(m == int(info["math_correct_30k"]) and n["if_archive"] == int(info["if_strict_correct"]),
          f"Archived counts disagree with CSV in {mid}")
    row = dict(
        model_id=mid, group=info["group"], lr=info["lr"], rank=info["lora_rank"],
        alpha=info["lora_alpha"], trainable_parameters=info["trainable_parameters"],
        math_n=len(math), math_pass=m, math_unscored=u, math_pass_eos=n["math_pass_eos"],
        math_at_cap=n["math_cap"], math_pass_at_cap=n["math_pass_at_cap"],
        math_pass_with_closing_tag=n["math_pass_closed"],
        math_issues=" | ".join(math_issues), if_n=len(inst),
        if_original_pass=n["if_archive"], if_original_errors=n["if_errors"],
        if_pass=i, if_format_ok=n["if_format"], if_content_ok=n["if_content"],
        if_open_tag=n["if_open"], if_close_tag=n["if_close"],
        if_constraints_pass=n["if_constraints"], if_constraints_total=n["if_total"],
        if_previously_scored_label_changes=n["if_label_changes"],
        if_previously_scored_constraint_changes=n["if_check_changes"],
        original_macro_pct=info["domain_macro_acc_pct"],
        macro_pct=round(100 * (m+i) / 256, 2) if not u else "",
        macro_lower_pct=round(100 * (m+i) / 256, 2),
        macro_upper_pct=round(100 * (m+i+u) / 256, 2))
    return row, (math, inst)


def compare(a, b, vectors):
    ma, ia = vectors[a]
    mb, ib = vectors[b]
    check(None not in ma + mb, f"Unscored Math responses in contrast {a} vs {b}")
    out = dict(model_a=a, model_b=b)
    for metric, result in [
        ("macro", paired_macro_bootstrap(ma, mb, ia, ib)),
        ("math", paired_bootstrap(ma, mb)), ("if", paired_bootstrap(ia, ib)),
    ]:
        for suffix, value in zip(["diff_pp", "ci95_lower_pp", "ci95_upper_pp"], result):
            out[f"{metric}_{suffix}"] = value
    return out


def selection_sensitivity(vectors, meta):
    """Select on half of each domain, evaluate on the rest, then swap.

    All models get the same splits. Averaging uniformly over tied winners avoids
    favoring lower or higher rates. These repeated splits recycle the same data
    and are descriptive only. Repeat with both extremes for unresolved Math.
    """
    rng = np.random.default_rng(2026)
    halves = np.zeros((2000, 256), dtype=np.int32)
    for half in halves:
        for start in (0, 128):
            half[start + rng.choice(128, 64, replace=False)] = 1
    splits = np.concatenate((halves, 1 - halves), axis=0)
    groups = ["full_ft", "lora_r1_a32", "lora_r4_a32", "lora_r16_a32",
              "lora_mlp", "lora_attn"]
    rows = []
    for group in groups:
        ids = sorted((m for m in meta if meta[m]["group"] == group),
                     key=lambda m: float(meta[m]["lr"]))
        check(len(ids) == 5, f"Missing LR in {group}")
        for unknown in (0, 1):
            scores = np.array([[v if v is not None else unknown
                                for v in vectors[m][0] + vectors[m][1]]
                               for m in ids], dtype=np.int32)
            train = splits @ scores.T
            test = scores.sum(axis=1) - train
            mask = train == train.max(axis=1, keepdims=True)
            weights = mask / mask.sum(axis=1, keepdims=True)
            other_half = (weights * test).sum(axis=1).mean() * 100 / 128
            for mid, share in zip(ids, weights.mean(axis=0)):
                rows.append(dict(group=group, model_id=mid, lr=meta[mid]["lr"],
                                 unresolved_math_as=unknown, selection_pct=round(100*share, 2),
                                 group_other_half_macro_pct=round(other_half, 2)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    random.seed(2026)
    verifier = Verifier(ROOT / "mopd-experiments/vendor/open-mopd")
    dev_hash = sha(DATA.read_bytes())
    dev = {row["id"]: row for row in map(json.loads, DATA.read_text().splitlines())}
    hashes = {key: row_hash(row) for key, row in dev.items()}
    check(Counter(row["data_source"] for row in dev.values()) ==
          {"nemotron_if_rl": 128, "math_dapo_boxed": 128}, "Unexpected source or size")
    with (STUDY / "results/tml_all_models_30k_eval.csv").open() as handle:
        meta = {r["model_id"]:r for r in csv.DictReader(handle)}
    check(len(meta) == 41, "Expected the 41-model results table")
    vectors, models, corrections = {}, [], []
    for mid, info in meta.items():
        row, vectors[mid] = audit(mid, info, dev, dev_hash, hashes, verifier, corrections)
        models.append(row)
    print(f"Audited {len(meta)} models on {len(dev)} dev prompts per model.")
    print("Rescored IF errors", Counter(r["rescored_status"] for r in corrections))
    print("Changes to previously scored IF prompt labels",
          sum(r["if_previously_scored_label_changes"] for r in models))
    print("Changes to previously scored individual constraints",
          sum(r["if_previously_scored_constraint_changes"] for r in models))
    print("Unscored Math rows", sum(r["math_unscored"] for r in models), flush=True)
    save(output, "model_scores.csv", models)
    if corrections:
        save(output, "if_corrections.csv", corrections)
    save(output, "selection_check.csv", selection_sensitivity(vectors, meta))
    contrasts = [compare(a, b, vectors) for a, b in PAIRS]
    save(output, "paired_contrasts.csv", contrasts)
    print(f"Saved {len(contrasts)} paired contrasts in {output}")


if __name__ == "__main__":
    main()
