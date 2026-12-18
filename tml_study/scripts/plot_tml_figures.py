#!/usr/bin/env python3
"""Generate 4 white-background publication figures for the TML LoRA-MOPD study."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_ROOT = Path("/home/ubuntu/ee599/mopd-tml-study")
EVAL_ROOT = STUDY_ROOT / "results" / "evals"
CSV_PATH = STUDY_ROOT / "results" / "tml_all_models_30k_eval.csv"
SVD_CSV = Path("/home/ubuntu/ee599/mopd-final-web/tables/teacher_svd_layer18.csv")
DELTA_CSV = Path("/home/ubuntu/ee599/mopd-final-web/tables/teacher_delta_energy_36layers.csv")
OUT_DIRS = [STUDY_ROOT / "figures", Path("/home/ubuntu/ee599/mopd-final-web/figures")]

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cfd5cf",
    "axes.labelcolor": "#192b2d",
    "text.color": "#192b2d",
    "xtick.color": "#192b2d",
    "ytick.color": "#192b2d",
    "font.family": "DejaVu Sans",
    "font.size": 11.2,
    "axes.titlesize": 12.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.4,
    "xtick.labelsize": 10.4,
    "ytick.labelsize": 10.4,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cfd5cf",
})

PAL = {
    "ink": "#192b2d",
    "muted": "#596766",
    "full": "#192b2d",
    "r16": "#236c62",
    "r4_a32": "#3c50bc",
    "r4_a8": "#8c96c6",
    "r1": "#b95532",
    "mlp": "#2e7d32",
    "attn": "#a87924",
    "math": "#b95532",
    "if": "#236c62",
}


def save_both(fig: plt.Figure, stem: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.png", dpi=220, facecolor="#ffffff", bbox_inches="tight")
        fig.savefig(d / f"{stem}.pdf", facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.{{png,pdf}}")


def load_rows() -> list[dict]:
    with CSV_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("math_correct_30k", "if_strict_correct", "math_tokencap_30k"):
            r[k] = int(r[k])
        for k in ("math_acc_30k_pct", "if_strict_acc_pct", "domain_macro_acc_pct", "math_tokencap_pct"):
            r[k] = float(r[k])
        for k in ("lr", "clip24_mean", "clip24_math", "clip24_if"):
            r[k] = float(r[k]) if r[k] not in ("", "-", None) else None
    return rows


def make_fig1(rows: list[dict]) -> None:
    by_id = {r["model_id"]: r for r in rows}
    # Pick best r=4 (alpha=32) if present, else fallback
    r4_cands = [r for r in rows if r["group"] == "lora_r4_a32"]
    best_r4_id = max(r4_cands, key=lambda r: r["domain_macro_acc_pct"])["model_id"] if r4_cands else "lora-C100-lr5e5-seed29"
    r4_row = by_id.get(best_r4_id, {})
    r4_lab = (f"LoRA r={r4_row.get('lora_rank', '?')} Peak ({r4_row['lr']:.0e})"
              if r4_row.get("lr") is not None else "LoRA Peak")
    targets = [
        ("MixSFT", "MixSFT (Base)", "#6e7776", "--", "o"),
        ("RL-Math", "RL-Math (Teacher)", PAL["math"], "-", "s"),
        ("full-C100-lr3e6-seed29", "Full-Weight MOPD (3e-6)", PAL["full"], "-", "D"),
        (best_r4_id, r4_lab, PAL["r4_a32"], "-", "^"),
    ]
    budgets = ["4096", "8192", "16384", "24576", "30000"]
    x = np.arange(len(budgets))
    labels = ["4k", "8k\n(Prior Cap)", "16k", "24k", "30k\n(Open-MOPD)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), facecolor="#ffffff")
    for mid, lab, col, ls, mk in targets:
        sp = EVAL_ROOT / mid / "summary.json"
        if not sp.is_file():
            continue
        s = json.loads(sp.read_text())["math"]["budgets"]
        accs = [s[b]["acc_pct"] for b in budgets]
        caps = [100.0 * s[b]["at_or_above_budget"] / 128.0 for b in budgets]
        ax1.plot(x, accs, color=col, linestyle=ls, marker=mk, lw=2.2, ms=6.5, label=lab)
        ax2.plot(x, caps, color=col, linestyle=ls, marker=mk, lw=2.2, ms=6.5, label=lab)

    for ax, title, ylab in [
        (ax1, "A. Math Pass@1 vs. Generation Budget (N=128)", "Solved Prompts (%)"),
        (ax2, "B. Truncated Math Trajectories vs. Budget", "Trajectories >= Budget (%)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylab)
        ax.set_title(title, pad=10)
        ax.grid(True, ls=":", lw=0.7, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax1.axvline(1, color="#b95532", ls=":", lw=1.2, alpha=0.6)
    ax2.axvline(1, color="#b95532", ls=":", lw=1.2, alpha=0.6)
    ax1.set_ylim(0, 65)
    ax2.set_ylim(0, 105)
    ax1.legend(loc="upper left", fontsize=9.6)
    ax2.legend(loc="upper right", fontsize=9.6)
    fig.tight_layout(w_pad=2.4)
    save_both(fig, "fig1_math_token_budget_curve")


def series_for(rows: list[dict], group: str) -> list[dict]:
    return sorted([r for r in rows if r["group"] == group and r["lr"] is not None], key=lambda r: r["lr"])


def make_fig2(rows: list[dict]) -> None:
    specs = [
        ("full_ft", "Full-Weight (3,075M, 100%)", PAL["full"], "-", "D"),
        ("lora_r16_a32", "LoRA r=16 (30.2M, α=32)", PAL["r16"], "-", "o"),
        ("lora_r4_a32", "LoRA r=4 (7.56M, α=32)", PAL["r4_a32"], "-", "^"),
        ("lora_r1_a32", "LoRA r=1 (1.89M, α=32)", PAL["r1"], "-", "s"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), facecolor="#ffffff")
    for grp, lab, col, ls, mk in specs:
        pts = series_for(rows, grp)
        if not pts:
            continue
        lrs = [p["lr"] for p in pts]
        axes[0].plot(lrs, [p["domain_macro_acc_pct"] for p in pts], color=col, ls=ls, marker=mk, lw=2.2, ms=6.5, label=lab)
        axes[1].plot(lrs, [p["if_strict_acc_pct"] for p in pts], color=col, ls=ls, marker=mk, lw=2.2, ms=6.5, label=lab)

    mix_macro = next((r["domain_macro_acc_pct"] for r in rows if r["model_id"] == "MixSFT"), None)
    mix_if = next((r["if_strict_acc_pct"] for r in rows if r["model_id"] == "MixSFT"), None)
    if mix_macro is not None:
        axes[0].axhline(mix_macro, color="#777", ls=":", lw=1.3, label="MixSFT Base")
    if mix_if is not None:
        axes[1].axhline(mix_if, color="#777", ls=":", lw=1.3, label="MixSFT Base")

    titles = ["A. Domain Macro Accuracy vs. LR", "B. Strict IF Accuracy vs. LR"]
    ylabs = ["Domain Macro Acc (%)", "Strict IF Acc (%)"]
    for ax, t, yl in zip(axes, titles, ylabs):
        ax.set_xscale("log")
        ax.set_xlabel("Learning Rate (log scale)")
        ax.set_ylabel(yl)
        ax.set_title(t, pad=10)
        ax.grid(True, which="major", ls=":", lw=0.7, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.4,
               bbox_to_anchor=(0.5, -0.04), frameon=True, facecolor="#ffffff", edgecolor="#cfd5cf")
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0), w_pad=2.4)
    save_both(fig, "fig2_tml_lr_sweep_curves")


def wilson_ci(k: int, n: int = 128) -> float:
    p = k / n
    z = 1.96
    return 100.0 * (z * np.sqrt(p * (1 - p) / n))


def make_fig3(rows: list[dict]) -> None:
    def best_in(grp: str) -> dict | None:
        c = [r for r in rows if r["group"] == grp]
        return max(c, key=lambda r: r["domain_macro_acc_pct"]) if c else None

    entries = []
    for label, grp in [
        ("MixSFT\n(Base)", "baseline"),
        ("FullFT\n(100%)", "full_ft"),
        ("LoRA\nr=16 (0.98%)", "lora_r16_a32"),
        ("LoRA\nr=4 (0.25%)", "lora_r4_a32"),
        ("LoRA\nr=1 (0.06%)", "lora_r1_a32"),
    ]:
        r = best_in(grp)
        if r:
            entries.append((label, r))

    if not entries:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), facecolor="#ffffff",
                                   gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(entries)) * 1.24
    w = 0.27
    gap = 0.028
    m_vals = [r["math_acc_30k_pct"] for _, r in entries]
    i_vals = [r["if_strict_acc_pct"] for _, r in entries]
    mac_vals = [r["domain_macro_acc_pct"] for _, r in entries]
    m_err = [wilson_ci(r["math_correct_30k"]) for _, r in entries]
    i_err = [wilson_ci(r["if_strict_correct"]) for _, r in entries]
    ax1.bar(x - w - gap, m_vals, width=w, yerr=m_err, capsize=2.5, error_kw={"lw": 1.0, "ecolor": "#333"}, color=PAL["math"], label="Math @ 30k")
    ax1.bar(x, i_vals, width=w, yerr=i_err, capsize=2.5, error_kw={"lw": 1.0, "ecolor": "#333"}, color=PAL["if"], label="Strict IF")
    ax1.bar(x + w + gap, mac_vals, width=w, color=PAL["r4_a32"], label="Domain Macro")
    for xi, (_, r) in zip(x, entries):
        ax1.text(xi + w + gap + 0.05, r["domain_macro_acc_pct"] + 1.2, f"{r['domain_macro_acc_pct']:.1f}%", ha="center", fontsize=8.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=9.8)
    ax1.set_ylim(0, 74)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("A. LR-Tuned Peak Performance Across Rank Floor", pad=9)
    ax1.legend(loc="upper left", fontsize=9.5, ncol=3)
    ax1.grid(True, axis="y", ls=":", lw=0.7, alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Single vs Multi teacher comparison at FullFT and r=1 (if available)
    by_id = {r["model_id"]: r for r in rows}
    ctrl_specs = [
        ("Full Math-Only", by_id.get("full-A100-lr3e6-seed29")),
        ("Full IF-Only", by_id.get("full-B100-lr3e6-seed29")),
        ("Full Multi-Teacher", best_in("full_ft")),
    ]
    r1_a = sorted([r for r in rows if r["group"] == "single_teacher_ctrl" and "-r1-" in r["model_id"] and "armA" in r["model_id"]],
                  key=lambda r: 0 if r["lr"] == 5e-5 else 1)
    r1_b = sorted([r for r in rows if r["group"] == "single_teacher_ctrl" and "-r1-" in r["model_id"] and "armB" in r["model_id"]],
                  key=lambda r: 0 if r["lr"] == 5e-5 else 1)
    if r1_a:
        ctrl_specs.append(("r=1 Math-Only", r1_a[0]))
    if r1_b:
        ctrl_specs.append(("r=1 IF-Only", r1_b[0]))
    r1_c = best_in("lora_r1_a32")
    if r1_c:
        ctrl_specs.append(("r=1 Multi-Teacher", r1_c))

    ctrl_specs = [(lbl, r) for lbl, r in ctrl_specs if r is not None]
    xc = np.arange(len(ctrl_specs))
    wc = 0.34
    ax2.bar(xc - wc / 2, [r["math_acc_30k_pct"] for _, r in ctrl_specs], width=wc, color=PAL["math"], label="Math @ 30k")
    ax2.bar(xc + wc / 2, [r["if_strict_acc_pct"] for _, r in ctrl_specs], width=wc, color=PAL["if"], label="Strict IF")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in ctrl_specs], fontsize=9.2, rotation=18, ha="right")
    ax2.set_ylim(0, 74)
    ax2.set_ylabel("Domain Accuracy (%)")
    ax2.set_title("B. Single- vs. Multi-Teacher Controls", pad=9)
    ax2.legend(loc="upper right", ncol=2, fontsize=9.2)
    ax2.grid(True, axis="y", ls=":", lw=0.7, alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=2.2)
    save_both(fig, "fig3_rank_floor_and_single_vs_multi")


def make_fig4(rows: list[dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), facecolor="#ffffff")
    specs = [
        ("lora_r4_a32", "All-Linear (Attn + MLP) r=4 (7.56M)", PAL["r4_a32"], "^"),
        ("lora_mlp", "MLP-Only r=5 (7.05M)", PAL["mlp"], "s"),
        ("lora_attn", "Attention-Only r=16 (7.67M)", PAL["attn"], "o"),
    ]
    all_y = []
    for grp, lab, col, mk in specs:
        pts = series_for(rows, grp)
        if pts:
            ys = [p["domain_macro_acc_pct"] for p in pts]
            all_y.extend(ys)
            ax1.plot([p["lr"] for p in pts], ys,
                     color=col, marker=mk, lw=2.2, ms=6.5, label=lab)
    full_best = max([r for r in rows if r["group"] == "full_ft"], key=lambda r: r["domain_macro_acc_pct"], default=None)
    if full_best:
        all_y.append(full_best["domain_macro_acc_pct"])
        ax1.axhline(full_best["domain_macro_acc_pct"], color=PAL["full"], ls="--", lw=1.4, label=f"FullFT Peak ({full_best['domain_macro_acc_pct']:.1f}%)")
    ax1.set_xscale("log")
    ax1.set_xlim(7e-6, 7e-4)
    ymin = max(0.0, min(all_y) - 4.0) if all_y else 44.0
    ymax = max(60.5, max(all_y) + 2.5) if all_y else 60.5
    ax1.set_ylim(min(ymin, 43.0), ymax)
    ax1.set_xlabel("Learning Rate (log scale)")
    ax1.set_ylabel("Domain Macro Accuracy (%)")
    ax1.set_title("A. Parameter-Matched Layer Placement (~7.5M)", pad=9)
    ax1.grid(True, ls=":", lw=0.7, alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="best", fontsize=9.4)

    # Panel B: Teacher update-energy share across all 36 layers + Layer-18 normalized SVD callout
    if DELTA_CSV.is_file():
        with DELTA_CSV.open(encoding="utf-8") as f:
            drows = [r for r in csv.DictReader(f) if r["scope"] == "All 36 Layers"]
        by_t = {r["teacher"]: r for r in drows}
        cats = ["Attention (q, k, v, o)\n13.4% of Block Params", "MLP (gate, up, down)\n86.6% of Block Params"]
        x = np.arange(len(cats))
        w = 0.30
        m_vals = [float(by_t["RL-Math"]["attn_share_pct"]), float(by_t["RL-Math"]["mlp_share_pct"])]
        i_vals = [float(by_t["RL-IF"]["attn_share_pct"]), float(by_t["RL-IF"]["mlp_share_pct"])]
        ax2.bar(x - w / 2, m_vals, width=w, color=PAL["math"], label="RL-Math ΔW")
        ax2.bar(x + w / 2, i_vals, width=w, color=PAL["if"], label="RL-IF ΔW")
        for xi, mv, iv in zip(x, m_vals, i_vals):
            ax2.text(xi - w / 2, mv + 1.8, f"{mv:.1f}%", ha="center", fontsize=9.4, fontweight="bold", color=PAL["math"])
            ax2.text(xi + w / 2, iv + 1.8, f"{iv:.1f}%", ha="center", fontsize=9.4, fontweight="bold", color=PAL["if"])
        ax2.set_xticks(x)
        ax2.set_xticklabels(cats, fontsize=9.8)
        ax2.set_ylim(0, 104)
        ax2.set_ylabel("Share of Teacher ||ΔW||²_F (%)")
        ax2.set_title("B. Teacher Update Energy Share (All 36 Layers)", pad=9)
        ax2.legend(loc="upper left", fontsize=9.4)
        ax2.grid(True, axis="y", ls=":", lw=0.7, alpha=0.55)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.text(
            -0.38, 52.0,
            "Layer-18 Top-16 SVD / Random:\n• MLP: 6.3× (Math), 2.2× (IF)\n• Attn: 4.2× (Math), 1.8× (IF)",
            fontsize=8.7, va="center",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f7f9f8", edgecolor="#cfd5cf", lw=0.9),
        )

    fig.tight_layout(w_pad=2.2)
    save_both(fig, "fig4_layer_placement_and_svd")


def main() -> None:
    rows = load_rows()
    make_fig1(rows)
    make_fig2(rows)
    make_fig3(rows)
    make_fig4(rows)


if __name__ == "__main__":
    main()
