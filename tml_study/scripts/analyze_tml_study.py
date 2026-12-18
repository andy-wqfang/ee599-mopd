#!/usr/bin/env python3
"""Aggregate Wave 0/1/2 30k-eval and training dynamics into clean TML study CSVs + bootstrap CIs."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import random
import shutil
import statistics

STUDY_ROOT = Path("/home/ubuntu/ee599/mopd-tml-study")
MECH_ROOT = Path("/home/ubuntu/ee599/mopd-mechanistic")
RESULTS_EVAL = STUDY_ROOT / "results" / "evals"
RESULTS_RUNS = STUDY_ROOT / "results" / "runs"
OUT_DIR = STUDY_ROOT / "results"
WEB_TABLES_DIR = Path("/home/ubuntu/ee599/mopd-final-web/tables")
PRIOR_DYN_CSV = WEB_TABLES_DIR / "training_dynamics_and_caps.csv"

PARAM_COUNTS = {
    "MixSFT": 0,
    "RL-Math": 3075098624,
    "RL-IF": 3075098624,
}


def load_prior_dynamics() -> dict[str, dict]:
    out = {}
    if not PRIOR_DYN_CSV.is_file():
        return out
    with PRIOR_DYN_CSV.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["run_id"]] = row
    return out


def extract_run_dynamics(run_dir: Path) -> dict | None:
    status_p = run_dir / "status.json"
    train_p = run_dir / "training.jsonl"
    cfg_p = run_dir / "resolved_config.json"
    meta_p = run_dir / "tml_meta.json"
    if not (status_p.is_file() and train_p.is_file() and cfg_p.is_file()):
        return None
    status = json.loads(status_p.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    steps = [json.loads(line) for line in train_p.read_text(encoding="utf-8").splitlines()
             if line.strip() and '"event": "optimizer_step"' in line]
    steps24 = [s for s in steps if int(s.get("step_in_batch", 0)) in (2, 3, 4)]
    c_math = [float(x["clip_fraction"]) for s in steps24 for x in s.get("samples", []) if x.get("domain") == "math"]
    c_if = [float(x["clip_fraction"]) for s in steps24 for x in s.get("samples", []) if x.get("domain") == "if"]
    gnorms = [float(s["gradient_norm"]) for s in steps if s.get("gradient_norm") is not None]
    clip24_math = sum(c_math) / len(c_math) if c_math else None
    clip24_if = sum(c_if) / len(c_if) if c_if else None
    vals = [x for x in (clip24_math, clip24_if) if x is not None]
    return {
        "trainable_parameters": status.get("trainable_parameters", ""),
        "param_pct": round(100.0 * status.get("trainable_parameters", 0) / 3075098624, 3) if status.get("trainable_parameters") else "",
        "lr": cfg["training"]["lr"],
        "lora_rank": cfg["training"]["lora_rank"] if cfg["parameterization"] == "lora" else "Full",
        "lora_alpha": cfg["training"]["lora_alpha"] if cfg["parameterization"] == "lora" else "-",
        "preset": meta.get("target_modules_preset", "full" if cfg["parameterization"] == "full" else "all"),
        "arm": cfg["arm"],
        "seed": cfg["seed"],
        "optimizer_steps": status.get("optimizer_steps", len(steps)),
        "mean_grad_norm": round(statistics.mean(gnorms), 4) if gnorms else "",
        "max_grad_norm": round(max(gnorms), 4) if gnorms else "",
        "clip24_math": round(clip24_math, 4) if clip24_math is not None else "",
        "clip24_if": round(clip24_if, 4) if clip24_if is not None else "",
        "clip24_mean": round(sum(vals) / len(vals), 4) if vals else "",
        "train_elapsed_s": round(status.get("elapsed_seconds", 0.0), 1),
    }


def classify_model(model_id: str, dyn: dict | None) -> tuple[str, str]:
    if model_id in ("MixSFT", "RL-Math", "RL-IF"):
        return ("baseline" if model_id == "MixSFT" else "teacher"), model_id
    if model_id.startswith("full-A100") or model_id.startswith("full-B100") or "-armA-" in model_id or "-armB-" in model_id or "B100" in model_id:
        return "single_teacher_ctrl", model_id
    if model_id.startswith("full-"):
        return "full_ft", model_id
    if "-attn-" in model_id:
        return "lora_attn", model_id
    if "-mlp-" in model_id:
        return "lora_mlp", model_id
    if "-r4-lr" in model_id:
        return "lora_r4_a8", model_id
    if "-r4-a32-" in model_id:
        return "lora_r4_a32", model_id
    if "-r1-a32-" in model_id:
        return "lora_r1_a32", model_id
    return "lora_r16_a32", model_id


def infer_lr_from_id(model_id: str) -> float | str:
    for tag, val in [
        ("lr3e7", 3e-7), ("lr1e6", 1e-6), ("lr3e6", 3e-6), ("lr6e6", 6e-6),
        ("lr1e5", 1e-5), ("lr5e5", 5e-5), ("lr1e4", 1e-4), ("lr15e5", 1.5e-4),
        ("lr2e4", 2e-4), ("lr5e4", 5e-4), ("lr15e4", 1.5e-3),
    ]:
        if tag in model_id:
            return val
    return ""


def infer_meta_for_wave0(model_id: str, prior: dict[str, dict]) -> dict:
    p = prior.get(model_id, {})
    lr = infer_lr_from_id(model_id)
    clip_m = p.get("clip24_math", "")
    clip_i = p.get("clip24_if", "")
    clip_mean = p.get("clip24_mean", "")
    gn = p.get("mean_grad_norm", "")
    mgn = p.get("max_grad_norm", "")
    if model_id == "MixSFT":
        return dict(trainable_parameters=0, param_pct=0.0, lr="-", lora_rank="-", lora_alpha="-", preset="baseline", arm="-", seed="-", optimizer_steps=0, mean_grad_norm="", max_grad_norm="", clip24_math="", clip24_if="", clip24_mean="", train_elapsed_s="")
    if model_id in ("RL-Math", "RL-IF"):
        return dict(trainable_parameters=3075098624, param_pct=100.0, lr="-", lora_rank="Teacher", lora_alpha="-", preset="teacher", arm="-", seed="-", optimizer_steps="-", mean_grad_norm="", max_grad_norm="", clip24_math="", clip24_if="", clip24_mean="", train_elapsed_s="")
    if model_id.startswith("full-"):
        arm = "A" if "A100" in model_id else ("B" if "B100" in model_id else "C")
        return dict(trainable_parameters=3075098624, param_pct=100.0, lr=lr, lora_rank="Full", lora_alpha="-", preset="full", arm=arm, seed=29, optimizer_steps=32, mean_grad_norm=gn, max_grad_norm=mgn, clip24_math=clip_m, clip24_if=clip_i, clip24_mean=clip_mean, train_elapsed_s="")
    if "-r4-" in model_id:
        arm = "B" if "B100" in model_id else "C"
        return dict(trainable_parameters=7557120, param_pct=0.246, lr=lr, lora_rank=4, lora_alpha=8, preset="all", arm=arm, seed=29, optimizer_steps=32, mean_grad_norm=gn, max_grad_norm=mgn, clip24_math=clip_m, clip24_if=clip_i, clip24_mean=clip_mean, train_elapsed_s="")
    return dict(trainable_parameters=30228480, param_pct=0.983, lr=lr, lora_rank=16, lora_alpha=32, preset="all", arm="C", seed=29, optimizer_steps=32, mean_grad_norm=gn, max_grad_norm=mgn, clip24_math=clip_m, clip24_if=clip_i, clip24_mean=clip_mean, train_elapsed_s="")


def load_binary_vectors(eval_dir: Path) -> dict[str, dict[str, int]]:
    gz = eval_dir / "responses.jsonl.gz"
    out = {"math": {}, "if": {}}
    if not gz.is_file():
        return out
    with gzip.open(gz, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["domain"]][r["id"]] = 1 if r["verification"]["status"] == "pass" else 0
    return out


def paired_bootstrap(vec_a: list[int], vec_b: list[int], n_boot: int = 10000, seed: int = 2026) -> tuple[float, float, float]:
    n = len(vec_a)
    assert n == len(vec_b) and n > 0
    rng = random.Random(seed)
    diffs = []
    pairs = list(zip(vec_a, vec_b))
    for _ in range(n_boot):
        s_a = 0
        s_b = 0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            s_a += a
            s_b += b
        diffs.append(100.0 * (s_a - s_b) / n)
    diffs.sort()
    obs = 100.0 * (sum(vec_a) - sum(vec_b)) / n
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return round(obs, 2), round(lo, 2), round(hi, 2)


def paired_macro_bootstrap(m_a: list[int], m_b: list[int], i_a: list[int], i_b: list[int],
                           n_boot: int = 10000, seed: int = 2026) -> tuple[float, float, float]:
    n_m, n_i = len(m_a), len(i_a)
    rng = random.Random(seed)
    m_pairs = list(zip(m_a, m_b))
    i_pairs = list(zip(i_a, i_b))
    diffs = []
    for _ in range(n_boot):
        ma = sum_mb = ia = ib = 0
        for _ in range(n_m):
            a, b = m_pairs[rng.randrange(n_m)]
            ma += a; sum_mb += b
        for _ in range(n_i):
            a, b = i_pairs[rng.randrange(n_i)]
            ia += a; ib += b
        diffs.append(50.0 * ((ma - sum_mb) / n_m + (ia - ib) / n_i))
    diffs.sort()
    obs = 50.0 * ((sum(m_a) - sum(m_b)) / n_m + (sum(i_a) - sum(i_b)) / n_i)
    return round(obs, 2), round(diffs[int(0.025 * n_boot)], 2), round(diffs[int(0.975 * n_boot)], 2)


def find_run_dynamics(model_id: str) -> dict | None:
    """Check TML results/runs plus read-only Wave-0 local run/checkpoint dirs."""
    candidates = [
        RESULTS_RUNS / model_id,
        MECH_ROOT / "runs-lora-study" / model_id,
        MECH_ROOT / "checkpoints" / model_id,
    ]
    for cand in candidates:
        dyn = extract_run_dynamics(cand)
        if dyn is not None:
            return dyn
    return None


def main() -> None:
    prior = load_prior_dynamics()
    rows = []
    vectors = {}
    for s_path in sorted(RESULTS_EVAL.glob("*/summary.json")):
        mid = s_path.parent.name
        if mid == "MixSFT-if-sanity":
            continue
        s = json.loads(s_path.read_text(encoding="utf-8"))
        if "math" not in s or "if" not in s:
            continue
        dyn = find_run_dynamics(mid) or infer_meta_for_wave0(mid, prior)
        group, _ = classify_model(mid, dyn)
        m = s["math"]
        i = s["if"]
        b = m.get("budgets", {})
        row = {
            "model_id": mid,
            "group": group,
            "preset": dyn["preset"],
            "arm": dyn["arm"],
            "seed": dyn["seed"],
            "lora_rank": dyn["lora_rank"],
            "lora_alpha": dyn["lora_alpha"],
            "lr": dyn["lr"],
            "trainable_parameters": dyn["trainable_parameters"],
            "param_pct": dyn["param_pct"],
            "math_correct_30k": m["correct"],
            "math_acc_30k_pct": m["acc_pct"],
            "math_8k": b.get("8192", {}).get("correct", ""),
            "math_16k": b.get("16384", {}).get("correct", ""),
            "math_24k": b.get("24576", {}).get("correct", ""),
            "math_tokencap_30k": m["tokencap"],
            "math_tokencap_pct": m["tokencap_pct"],
            "math_mean_tokens": m["mean_tokens"],
            "if_strict_correct": i["strict_correct"],
            "if_strict_acc_pct": i["strict_acc_pct"],
            "if_instr_correct": i["instr_correct"],
            "if_instr_total": i["instr_total"],
            "if_instr_acc_pct": i["instr_acc_pct"],
            "if_think_closed": i["think_closed"],
            "if_mean_tokens": i["mean_tokens"],
            "domain_macro_acc_pct": s["domain_macro_acc_pct"],
            "clip24_math": dyn["clip24_math"],
            "clip24_if": dyn["clip24_if"],
            "clip24_mean": dyn["clip24_mean"],
            "mean_grad_norm": dyn["mean_grad_norm"],
            "max_grad_norm": dyn["max_grad_norm"],
            "train_elapsed_s": dyn["train_elapsed_s"],
            "eval_elapsed_s": round(s.get("total_elapsed_seconds", 0.0), 1),
        }
        rows.append(row)
        vectors[mid] = load_binary_vectors(s_path.parent)

    out_csv = OUT_DIR / "tml_all_models_30k_eval.csv"
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} rows to {out_csv}")

    # Find best LR per group
    best_by_group = {}
    for r in rows:
        g = r["group"]
        if g not in best_by_group or r["domain_macro_acc_pct"] > best_by_group[g]["domain_macro_acc_pct"]:
            best_by_group[g] = r

    candidate_pairs = [
        ("FullFT 3e-6 vs MixSFT", "full-C100-lr3e6-seed29", "MixSFT"),
        ("FullFT 3e-6 vs RL-Math", "full-C100-lr3e6-seed29", "RL-Math"),
        ("FullFT 3e-6 vs RL-IF", "full-C100-lr3e6-seed29", "RL-IF"),
        ("Fixed-alpha=32 vs Naive alpha=8 at r=4 lr=5e-5", "lora-all-r4-a32-lr5e5-seed29", "lora-C100-r4-lr5e5-seed29"),
        ("Fixed-alpha=32 vs Naive alpha=8 at r=4 Peak", "lora-all-r4-a32-lr1e4-seed29", "lora-C100-r4-lr15e5-seed29"),
        ("Multi-Teacher r=1 vs Single-Teacher IF-Only r=1 (Matched lr=1e-4)", "lora-all-r1-a32-lr1e4-seed29", "lora-armB-r1-a32-lr1e4-seed29"),
        ("Multi-Teacher r=1 Peak vs Single-Teacher Math-Only r=1 (Matched lr=5e-5)", "lora-all-r1-a32-lr5e5-seed29", "lora-armA-r1-a32-lr5e5-seed29"),
        ("Multi-Teacher r=1 Peak vs Single-Teacher IF-Only r=1 (Matched lr=5e-5)", "lora-all-r1-a32-lr5e5-seed29", "lora-armB-r1-a32-lr5e5-seed29"),
    ]
    for label, g in [
        ("Best LoRA r=16 vs FullFT 3e-6", "lora_r16_a32"),
        ("Best LoRA r=4 (alpha=32) vs FullFT 3e-6", "lora_r4_a32"),
        ("Best LoRA r=1 (alpha=32) vs FullFT 3e-6", "lora_r1_a32"),
        ("Best MLP-Only r=5 vs Best Attn-Only r=16", "lora_mlp"),
    ]:
        if g == "lora_mlp" and "lora_mlp" in best_by_group and "lora_attn" in best_by_group:
            candidate_pairs.append((label, best_by_group["lora_mlp"]["model_id"], best_by_group["lora_attn"]["model_id"]))
        elif g in best_by_group:
            candidate_pairs.append((label, best_by_group[g]["model_id"], "full-C100-lr3e6-seed29"))

    if "lora_r1_a32" in best_by_group:
        candidate_pairs.append(("Multi-Teacher r=1 Peak vs Single-Teacher IF-Only r=1", best_by_group["lora_r1_a32"]["model_id"], "lora-armB-r1-a32-lr1e4-seed29"))
    if "lora_r4_a32" in best_by_group and "lora_attn" in best_by_group:
        candidate_pairs.append(("Best All-Linear r=4 vs Best Attn-Only r=16", best_by_group["lora_r4_a32"]["model_id"], best_by_group["lora_attn"]["model_id"]))
    if "lora_r4_a32" in best_by_group and "lora_mlp" in best_by_group:
        candidate_pairs.append(("Best All-Linear r=4 vs Best MLP-Only r=5", best_by_group["lora_r4_a32"]["model_id"], best_by_group["lora_mlp"]["model_id"]))

    contrasts = []
    for name, a_id, b_id in candidate_pairs:
        if a_id not in vectors or b_id not in vectors:
            continue
        va, vb = vectors[a_id], vectors[b_id]
        if not va["math"] or not vb["math"]:
            continue
        m_keys = sorted(va["math"])
        i_keys = sorted(va["if"])
        ma = [va["math"][k] for k in m_keys]
        mb = [vb["math"][k] for k in m_keys]
        ia = [va["if"][k] for k in i_keys]
        ib = [vb["if"][k] for k in i_keys]
        m_obs, m_lo, m_hi = paired_bootstrap(ma, mb)
        i_obs, i_lo, i_hi = paired_bootstrap(ia, ib)
        mac_obs, mac_lo, mac_hi = paired_macro_bootstrap(ma, mb, ia, ib)
        contrasts.append({
            "contrast": name,
            "model_a": a_id,
            "model_b": b_id,
            "math_diff_pp": m_obs, "math_ci95": f"[{m_lo:+.2f}, {m_hi:+.2f}]",
            "if_diff_pp": i_obs, "if_ci95": f"[{i_lo:+.2f}, {i_hi:+.2f}]",
            "macro_diff_pp": mac_obs, "macro_ci95": f"[{mac_lo:+.2f}, {mac_hi:+.2f}]",
        })

    c_csv = OUT_DIR / "tml_paired_bootstrap_contrasts.csv"
    if contrasts:
        with c_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(contrasts[0].keys()))
            writer.writeheader()
            writer.writerows(contrasts)
        print(f"Wrote {len(contrasts)} contrasts to {c_csv}")

    WEB_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    if out_csv.is_file():
        shutil.copy2(out_csv, WEB_TABLES_DIR / out_csv.name)
    if c_csv.is_file():
        shutil.copy2(c_csv, WEB_TABLES_DIR / c_csv.name)
    print(f"Synced final CSVs to {WEB_TABLES_DIR}")


if __name__ == "__main__":
    main()
