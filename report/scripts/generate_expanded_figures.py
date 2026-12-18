#!/usr/bin/env python3
"""Generate expanded, standalone figures in ../figures_expanded/ for main_expanded.tex.

Reads CSV files from ../data/ and leaves ../figures/ untouched.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

REPORT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPORT_DIR / "data"
OUT_DIR = REPORT_DIR / "figures_expanded"

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#aeb7bc",
    "axes.linewidth": 0.78,
    "axes.labelcolor": "#192b2d",
    "text.color": "#192b2d",
    "xtick.color": "#192b2d",
    "ytick.color": "#192b2d",
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#d0d7da",
    "legend.framealpha": 0.96,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "ink": "#192b2d",
    "muted": "#5c6b73",
    "base": "#6e7776",
    "r16": "#1b786c",
    "r4": "#2e4eb8",
    "r1": "#c2512d",
    "mlp": "#2a7b3b",
    "attn": "#b27616",
    "math": "#c2512d",
    "if": "#1b786c",
    "grid": "#dde3e6",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", facecolor="#ffffff", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=220, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, ls=":", lw=0.65, color=PAL["grid"], zorder=0)
    ax.tick_params(length=3.2, width=0.72)


def draw_box(ax: plt.Axes, x: float, y: float, w: float, h: float,
             fc: str, ec: str, lw: float = 1.15, rad: float = 1.8,
             ls: str = "-", zorder: int = 2) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.35,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)


def draw_arrow(ax: plt.Axes, xy_from: tuple[float, float], xy_to: tuple[float, float],
               col: str = "#5c6b73", lw: float = 1.35, rad: float = 0.0,
               ls: str = "-", zorder: int = 4) -> None:
    arr = FancyArrowPatch(
        xy_from, xy_to,
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        color=col, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(arr)


def make_fig1_overview() -> None:
    """Two-column pipeline schematic of two-teacher domain-routed MOPD with LoRA."""
    fig, ax = plt.subplots(figsize=(7.20, 2.62), facecolor="#ffffff")
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 102)
    ax.axis("off")

    # Stage headers along top band (well separated across x = 0..104)
    headers = [
        (10.0, "1. Mixed Batch"),
        (39.5, "2. On-Policy Rollouts"),
        (70.0, "3. Routed Scoring"),
        (93.75, "4. PPO Update"),
    ]
    for hx, title in headers:
        ax.text(hx, 96.0, title, ha="center", va="center", fontsize=7.5,
                fontweight="bold", color=PAL["ink"])

    # Stage 1: Mixed Batch (x = 1.0 .. 19.0)
    draw_box(ax, 1.0, 51.0, 18.0, 34.0, "#fdf5f2", PAL["math"], lw=1.2)
    ax.text(10.0, 77.5, "DAPO Math (16)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=PAL["math"])
    ax.text(10.0, 64.0, "Multi-step math\nVerify final\n\\boxed{ans}",
            ha="center", va="center", fontsize=6.4, color=PAL["ink"], linespacing=1.25)

    draw_box(ax, 1.0, 10.0, 18.0, 34.0, "#f2faf8", PAL["if"], lw=1.2)
    ax.text(10.0, 36.5, "Nemotron IF (16)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=PAL["if"])
    ax.text(10.0, 23.0, "1–3 verifiable rules\nStrict binary\nchecker",
            ha="center", va="center", fontsize=6.4, color=PAL["ink"], linespacing=1.25)

    # Stage 2: Student Container (x = 23.5 .. 55.5, width=32.0)
    draw_box(ax, 23.5, 10.0, 32.0, 78.0, "#f7f9fa", PAL["ink"], lw=1.3, rad=2.2)
    ax.text(39.5, 82.8, "SmolLM3-3B MixSFT + LoRA", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=PAL["ink"])
    ax.text(39.5, 74.2, "Frozen 3.08B base & LM head\nShared LoRA $(\\alpha/r)BA$ (0.06%–0.98%)",
            ha="center", va="center", fontsize=5.95, color=PAL["muted"], linespacing=1.28)

    # Student Math rollout sub-box (x = 25.0 .. 54.0, width=29.0)
    draw_box(ax, 25.0, 44.0, 29.0, 22.0, "#ffffff", PAL["math"], lw=0.95, rad=1.4)
    ax.text(39.5, 59.5, "<think> step-by-step ...",
            ha="center", va="center", fontsize=6.35, family="monospace", color=PAL["math"])
    ax.text(39.5, 50.0, "Train cap: 2,048  |  Eval cap: 30k tok",
            ha="center", va="center", fontsize=6.15, color=PAL["ink"])

    # Student IF rollout sub-box (x = 25.0 .. 54.0, width=29.0)
    draw_box(ax, 25.0, 15.0, 29.0, 22.0, "#ffffff", PAL["if"], lw=0.95, rad=1.4)
    ax.text(39.5, 30.5, "<think>\\n</think> reply",
            ha="center", va="center", fontsize=6.35, family="monospace", color=PAL["if"])
    ax.text(39.5, 21.0, "Empty prefix + rules (<=1,024 tok)",
            ha="center", va="center", fontsize=6.15, color=PAL["ink"])

    # Stage 3: Routed Frozen Teachers (x = 60.0 .. 80.0, width=20.0)
    draw_box(ax, 60.0, 51.0, 20.0, 34.0, "#fdf5f2", PAL["math"], lw=1.2)
    ax.text(70.0, 78.0, "Frozen RL-Math", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=PAL["math"])
    ax.text(70.0, 68.5, "Avg 16.6k tok/math", ha="center", va="center",
            fontsize=6.15, color=PAL["muted"])
    ax.text(70.0, 58.0, "Top-16 log-ratio\n$\\Delta_{t,v}$", ha="center", va="center",
            fontsize=6.4, color=PAL["ink"], fontweight="bold", linespacing=1.2)

    draw_box(ax, 60.0, 10.0, 20.0, 34.0, "#f2faf8", PAL["if"], lw=1.2)
    ax.text(70.0, 37.0, "Frozen RL-IF", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=PAL["if"])
    ax.text(70.0, 27.5, "Avg 231 tok/IF", ha="center", va="center",
            fontsize=6.15, color=PAL["muted"])
    ax.text(70.0, 17.0, "Top-16 log-ratio\n$\\Delta_{t,v}$", ha="center", va="center",
            fontsize=6.4, color=PAL["ink"], fontweight="bold", linespacing=1.2)

    # Stage 4: Length-Balanced PPO Update (x = 84.5 .. 103.0, width=18.5)
    draw_box(ax, 84.5, 16.0, 18.5, 63.0, "#f3f5fc", PAL["r4"], lw=1.25)
    ax.text(93.75, 70.5, "Token KL Reward", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color=PAL["r4"])
    ax.text(93.75, 57.5, "$r_{t,v} = \\tilde{p}_{\\theta_{\\mathrm{old}}}\\Delta_{t,v}$",
            ha="center", va="center", fontsize=6.6, color=PAL["ink"])
    ax.text(93.75, 43.0, "Length Weight\n$w_d \\propto 1 / N_{\\mathrm{tok},d}$",
            ha="center", va="center", fontsize=6.45, color=PAL["ink"], linespacing=1.25)
    ax.text(93.75, 26.0, "Clipped PPO\nUpdate (A, B)\n32 steps total",
            ha="center", va="center", fontsize=6.5, color=PAL["r4"], fontweight="bold", linespacing=1.25)

    # Arrows connecting Stages 1 -> 2 -> 3 -> 4 (stop cleanly at outer box edges)
    draw_arrow(ax, (19.5, 68.0), (24.5, 56.5), col=PAL["math"], lw=1.35)
    draw_arrow(ax, (19.5, 27.0), (24.5, 26.5), col=PAL["if"], lw=1.35)
    draw_arrow(ax, (54.5, 56.5), (59.5, 68.0), col=PAL["math"], lw=1.35)
    draw_arrow(ax, (54.5, 26.5), (59.5, 27.0), col=PAL["if"], lw=1.35)
    draw_arrow(ax, (80.5, 68.0), (84.0, 56.0), col=PAL["math"], lw=1.35)
    draw_arrow(ax, (80.5, 27.0), (84.0, 38.0), col=PAL["if"], lw=1.35)

    # Feedback gradient loop along bottom edge (y = 2.6) back to Student LoRA
    ax.plot([93.75, 93.75, 39.5, 39.5], [15.4, 2.6, 2.6, 9.2],
            color=PAL["r4"], lw=1.25, ls="--", zorder=3)
    draw_arrow(ax, (39.5, 5.5), (39.5, 9.3), col=PAL["r4"], lw=1.25)
    ax.text(67.0, 3.6, "Update shared LoRA weights (A, B) on-policy",
            ha="center", va="bottom", fontsize=6.4, color=PAL["r4"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none"))

    save_fig(fig, "fig1_mopd_overview")


def load_scores() -> dict[str, dict]:
    out = {}
    with (DATA_DIR / "model_scores.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = dict(r)
            for k in ("math_n", "math_pass", "math_unscored", "math_pass_eos", "if_n", "if_pass", "if_format_ok", "if_content_ok"):
                row[k] = int(row[k])
            row["lr_val"] = float(row["lr"]) if row["lr"] not in ("", "-") else None
            row["math_lo_pct"] = 100.0 * row["math_pass"] / row["math_n"]
            row["if_pct"] = 100.0 * row["if_pass"] / row["if_n"]
            row["macro_lo_pct"] = float(row["macro_lower_pct"])
            out[row["model_id"]] = row
    return out


def make_fig2_budget() -> None:
    """Single-column 2-panel Math horizon calibration under EOS-within-budget."""
    budgets = [4096, 8192, 16384, 24576, 30000]
    x = np.arange(len(budgets))
    x_labels = ["4k", "8k", "16k", "24k", "30k"]
    targets = [
        ("MixSFT", "MixSFT", PAL["base"], "--", "o"),
        ("RL-Math", "RL-Math", PAL["math"], "-", "s"),
        ("full-C100-lr3e6-seed29", "FullFT (3e-6)", PAL["ink"], "-", "D"),
        ("lora-all-r1-a32-lr5e5-seed29", "All-Lin. r=1 (5e-5)", PAL["r4"], "-", "^"),
    ]

    by_key = {}
    with (DATA_DIR / "budget_eos_curves.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_key[(r["model_id"], int(r["budget"]))] = (
                100.0 * int(r["eos_pass"]) / int(r["n"]),
                100.0 * int(r["incomplete"]) / int(r["n"]),
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.48, 2.18), facecolor="#ffffff")
    for mid, label, col, ls, mk in targets:
        eos_pass_pct = [by_key[(mid, b)][0] for b in budgets]
        incomplete_pct = [by_key[(mid, b)][1] for b in budgets]
        ax1.plot(x, eos_pass_pct, color=col, ls=ls, marker=mk, lw=1.5, ms=4.0, label=label, zorder=3)
        ax2.plot(x, incomplete_pct, color=col, ls=ls, marker=mk, lw=1.5, ms=4.0, label=label, zorder=3)

    for ax, title, ylab, ylim in [
        (ax1, "(a) Correct + EOS", "Solved (%) [N=128]", (0, 63)),
        (ax2, "(b) Incomplete @ Cap", "Not EOS w/in Cap (%)", (0, 108)),
    ]:
        style_ax(ax)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Max Token Cap")
        ax.set_ylabel(ylab)
        ax.set_title(title, pad=5, fontsize=8.4)
        ax.set_ylim(*ylim)
        ax.axvline(1, color=PAL["math"], ls=":", lw=1.0, alpha=0.65, zorder=2)

    ax1.annotate("8k: 21.9 vs 23.4%", xy=(1, 22.0), xytext=(1.35, 7.5),
                 fontsize=6.5, color=PAL["math"],
                 arrowprops=dict(arrowstyle="->", color=PAL["math"], lw=0.75))
    ax2.annotate("75% unfinished", xy=(1, 75.0), xytext=(1.5, 88.0),
                 fontsize=6.5, color=PAL["math"],
                 arrowprops=dict(arrowstyle="->", color=PAL["math"], lw=0.75))

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=6.9,
               bbox_to_anchor=(0.5, -0.05), columnspacing=1.0, handlelength=1.8, handletextpad=0.4)
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0), w_pad=0.95)
    save_fig(fig, "fig2_budget_calibration")


def make_fig3_lr(scores: dict[str, dict]) -> None:
    """Two-column 3-panel LR sweep curves (Math, Strict IF, Macro)."""
    specs = [
        ("full_ft", "FullFT (3,075M, 100%)", PAL["ink"], "-", "D"),
        ("lora_r16_a32", "All-Linear r=16 (30.2M, α=32)", PAL["r16"], "-", "o"),
        ("lora_r4_a32", "All-Linear r=4 (7.56M, α=32)", PAL["r4"], "-", "^"),
        ("lora_r1_a32", "All-Linear r=1 (1.89M, α=32)", PAL["r1"], "-", "s"),
    ]
    rows_list = list(scores.values())
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.28), facecolor="#ffffff")

    for grp, label, col, ls, mk in specs:
        pts = sorted([r for r in rows_list if r["group"] == grp and r["lr_val"] is not None],
                     key=lambda r: r["lr_val"])
        lrs = [p["lr_val"] for p in pts]
        axes[0].plot(lrs, [p["math_lo_pct"] for p in pts], color=col, ls=ls, marker=mk, lw=1.65, ms=4.3, label=label, zorder=3)
        axes[1].plot(lrs, [p["if_pct"] for p in pts], color=col, ls=ls, marker=mk, lw=1.65, ms=4.3, label=label, zorder=3)
        axes[2].plot(lrs, [p["macro_lo_pct"] for p in pts], color=col, ls=ls, marker=mk, lw=1.65, ms=4.3, label=label, zorder=3)

    mix = scores["MixSFT"]
    baselines = [mix["math_lo_pct"], mix["if_pct"], mix["macro_lo_pct"]]
    titles = [
        "(a) DAPO Math (30k Total) vs. LR",
        "(b) Nemotron Strict IF vs. LR",
        "(c) Domain Macro Avg vs. LR",
    ]
    ylabs = ["Math Solved (%)", "Strict IF Pass (%)", "Macro Accuracy (%)"]
    ylims = [(18, 66), (-4, 67), (8, 66)]

    for ax, base_y, title, ylab, ylim in zip(axes, baselines, titles, ylabs, ylims):
        style_ax(ax)
        ax.axhline(base_y, color=PAL["base"], ls=":", lw=1.15,
                   label="MixSFT Base" if ax is axes[0] else None, zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(2.0e-7, 7.5e-4)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Learning Rate (log axis)")
        ax.set_ylabel(ylab)
        ax.set_title(title, pad=6)

    axes[2].text(3.0e-6, 57.5, "3e-6", fontsize=6.8, color=PAL["ink"], ha="center", fontweight="bold")
    axes[2].text(7.5e-5, 60.4, "5e-5–1e-4", fontsize=6.8, color=PAL["r4"], ha="center", fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7.2,
               bbox_to_anchor=(0.5, -0.05), columnspacing=1.0, handlelength=1.7, handletextpad=0.45)
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0), w_pad=1.45)
    save_fig(fig, "fig3_lr_scaling_3panel")


def make_fig4_routing(scores: dict[str, dict]) -> None:
    """Two-column 2-panel Figure 4: (a) Math vs. Strict IF Trade-Off Scatter, (b) Paired Macro Differences Forest Plot."""
    contrasts = {}
    with (DATA_DIR / "paired_contrasts.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            contrasts[(r["model_a"], r["model_b"])] = r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.66), facecolor="#ffffff",
                                   gridspec_kw={"width_ratios": [1.08, 1.32]})

    pts = [
        ("MixSFT", "MixSFT", PAL["base"], "o", 42, 0.7, -1.7, "left"),
        ("RL-Math", "RL-Math", PAL["math"], "s", 44, -0.2, 1.8, "center"),
        ("RL-IF", "RL-IF", PAL["if"], "s", 44, -0.5, 1.9, "center"),
        ("full-A100-lr3e6-seed29", "Full Math-Only", PAL["math"], "P", 44, 0.7, 1.4, "left"),
        ("full-B100-lr3e6-seed29", "Full IF-Only", PAL["if"], "P", 44, 0.6, 1.6, "left"),
        ("lora-armA-r1-a32-lr5e5-seed29", "r=1 Math-Only", PAL["math"], "^", 44, -0.7, -1.9, "right"),
        ("lora-armB-r1-a32-lr5e5-seed29", "r=1 IF-Only", PAL["if"], "^", 44, 0.6, -1.8, "left"),
        ("full-C100-lr3e6-seed29", "FullFT (3e-6)", PAL["ink"], "D", 46, -0.7, -2.1, "right"),
        ("lora-all-r1-a32-lr5e5-seed29", "All-Lin. r=1", PAL["r1"], "*", 86, 0.9, -1.9, "left"),
        ("lora-all-r16-a32-lr1e4-seed29", "All-Lin. r=16", PAL["r16"], "o", 44, -0.5, 1.8, "center"),
        ("lora-all-r4-a32-lr1e4-seed29", "All-Lin. r=4", PAL["r4"], "^", 50, 0.7, 1.8, "left"),
        ("lora-attn-r16-a32-lr2e4-seed29", "Attn r=16", PAL["attn"], "p", 50, 0.8, 1.2, "left"),
        ("lora-mlp-r5-a32-lr2e4-seed29", "MLP r=5", PAL["mlp"], "h", 52, 0.2, -2.2, "center"),
    ]
    style_ax(ax1)
    mix_m, mix_i = scores["MixSFT"]["math_lo_pct"], scores["MixSFT"]["if_pct"]
    ax1.axvline(mix_m, color=PAL["base"], ls=":", lw=0.85, alpha=0.6)
    ax1.axhline(mix_i, color=PAL["base"], ls=":", lw=0.85, alpha=0.6)

    bold_set = {
        "lora-all-r1-a32-lr5e5-seed29",
        "lora-all-r4-a32-lr1e4-seed29",
        "full-C100-lr3e6-seed29",
        "lora-mlp-r5-a32-lr2e4-seed29",
        "lora-attn-r16-a32-lr2e4-seed29",
    }
    for mid, lbl, col, mk, sz, dx, dy, ha in pts:
        r = scores[mid]
        mx, iy = r["math_lo_pct"], r["if_pct"]
        ax1.scatter(mx, iy, color=col, marker=mk, s=sz, edgecolors="#ffffff", linewidths=0.55, zorder=4)
        ax1.text(mx + dx, iy + dy, lbl, fontsize=6.4, color=col, ha=ha, va="center",
                 fontweight="bold" if mid in bold_set else "normal", zorder=5)

    xs_diag = np.linspace(33, 63, 100)
    for mac, ls in [(50, ":"), (55, "--")]:
        ax1.plot(xs_diag, 2 * mac - xs_diag, color="#c2cbcf", ls=ls, lw=0.85, zorder=1)
    ax1.text(35.2, 62.6, "50% macro", fontsize=6.0, color="#839196", rotation=-26)
    ax1.text(46.2, 62.6, "55% macro", fontsize=6.0, color="#839196", rotation=-26)

    ax1.set_xlim(33.2, 65.8)
    ax1.set_ylim(33.5, 65.5)
    ax1.set_xlabel("DAPO Math (30k Total, %)")
    ax1.set_ylabel("Nemotron Strict IF (%)")
    ax1.set_title("(a) Two-Domain Consolidation Trade-Off", pad=6)

    full = "full-C100-lr3e6-seed29"
    r1 = "lora-all-r1-a32-lr5e5-seed29"
    r4 = "lora-all-r4-a32-lr1e4-seed29"
    r16 = "lora-all-r16-a32-lr1e4-seed29"
    mlp = "lora-mlp-r5-a32-lr2e4-seed29"
    attn = "lora-attn-r16-a32-lr2e4-seed29"

    cases = [
        (9.2, "r=1 vs. MixSFT", r1, "MixSFT", PAL["r1"]),
        (8.2, "r=1 vs. Math-Only", r1, "lora-armA-r1-a32-lr5e5-seed29", PAL["r1"]),
        (7.2, "r=1 vs. IF-Only", r1, "lora-armB-r1-a32-lr5e5-seed29", PAL["r1"]),
        (5.5, "r=4 vs. FullFT", r4, full, PAL["r4"]),
        (4.5, "r=1 vs. FullFT", r1, full, PAL["r4"]),
        (3.5, "r=16 vs. FullFT", r16, full, PAL["r4"]),
        (1.8, "MLP r=5 vs. Attn r=16", mlp, attn, PAL["mlp"]),
        (0.8, "All-Lin. r=4 vs. Attn", r4, attn, PAL["mlp"]),
        (-0.2, "MLP r=5 vs. All-Lin. r=4", mlp, r4, PAL["mlp"]),
    ]

    style_ax(ax2)
    ax2.grid(False)
    ax2.grid(True, axis="x", ls=":", lw=0.65, color=PAL["grid"], zorder=0)
    ax2.axvline(0.0, color=PAL["ink"], lw=1.0, zorder=2)
    ax2.axhline(6.35, color="#e1e6e8", lw=0.8)
    ax2.axhline(2.65, color="#e1e6e8", lw=0.8)

    y_ticks, y_labs = [], []
    for y, lbl, a, b, col in cases:
        row = contrasts[(a, b)]
        d = float(row["macro_diff_pp"])
        lo = float(row["macro_ci95_lower_pp"])
        hi = float(row["macro_ci95_upper_pp"])
        ax2.plot([lo, hi], [y, y], color=col, lw=1.65, marker="|", ms=6.0, mew=1.25, zorder=3)
        ax2.scatter(d, y, color=col, s=28, edgecolors="#ffffff", linewidths=0.5, zorder=4)
        ax2.text(23.0, y, f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                 fontsize=6.4, color=col, va="center", ha="left")
        y_ticks.append(y)
        y_labs.append(lbl)

    ax2.set_yticks(y_ticks)
    ax2.set_yticklabels(y_labs, fontsize=7.0)
    ax2.set_xlim(-7.8, 40.5)
    ax2.set_xticks([-5, 0, 5, 10, 15, 20])
    ax2.set_ylim(-0.9, 10.0)
    ax2.set_xlabel("Macro Diff. (pp, 95% Paired Bootstrap CI)")
    ax2.set_title("(b) Paired Macro Contrasts (pp)", pad=6)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig4_routing_and_contrasts")


def make_fig5_placement(scores: dict[str, dict]) -> None:
    """Two-column 3-panel Figure 5:
    (a) Placement Macro vs LR, (b) High-LR Strict IF Tolerance, (c) 252-Projection Teacher Update Energy.
    """
    rows_list = list(scores.values())
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.08, 2.32), facecolor="#ffffff")

    # (a) Placement Macro vs LR & (b) High-LR IF Tolerance
    specs = [
        ("lora_mlp", "MLP-Only r=5 (7.05M)", PAL["mlp"], "-", "s"),
        ("lora_r4_a32", "All-Linear r=4 (7.56M)", PAL["r4"], "-", "^"),
        ("lora_attn", "Attn-Only r=16 (7.67M)", PAL["attn"], "-", "o"),
    ]
    for grp, label, col, ls, mk in specs:
        pts = sorted([r for r in rows_list if r["group"] == grp and r["lr_val"] is not None],
                     key=lambda r: r["lr_val"])
        lrs = [p["lr_val"] for p in pts]
        ax1.plot(lrs, [p["macro_lo_pct"] for p in pts], color=col, ls=ls, marker=mk, lw=1.65, ms=4.3, label=label, zorder=3)
        ax2.plot(lrs, [p["if_pct"] for p in pts], color=col, ls=ls, marker=mk, lw=1.65, ms=4.3, label=label, zorder=3)

    r1_pts = sorted([r for r in rows_list if r["group"] == "lora_r1_a32" and r["lr_val"] is not None],
                    key=lambda r: r["lr_val"])
    ax2.plot([p["lr_val"] for p in r1_pts], [p["if_pct"] for p in r1_pts],
             color=PAL["r1"], ls=":", marker="D", lw=1.3, ms=3.4, label="All-Linear r=1 (1.89M)", zorder=2)

    full_peak = scores["full-C100-lr3e6-seed29"]["macro_lo_pct"]
    ax1.axhline(full_peak, color=PAL["ink"], ls="--", lw=1.15, label="FullFT Peak (53.91%)", zorder=2)

    for ax, title, ylab, ylim in [
        (ax1, "(a) Placement Macro vs. LR", "Macro Accuracy (%)", (18, 64)),
        (ax2, "(b) High-LR IF Tolerance", "Strict IF Pass (%)", (-4, 67)),
    ]:
        style_ax(ax)
        ax.set_xscale("log")
        ax.set_xlim(7.0e-6, 7.5e-4)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Learning Rate (log axis)")
        ax.set_ylabel(ylab)
        ax.set_title(title, pad=6)

    ax1.text(2.0e-4, 59.6, "56.6–57.8%", fontsize=6.6, color=PAL["ink"], ha="center", fontweight="bold")

    # (c) Teacher Update Energy (right panel)
    with (DATA_DIR / "teacher_energy.csv").open(encoding="utf-8") as f:
        erows = list(csv.DictReader(f))
    agg = {}
    for t in ("math_teacher", "if_teacher"):
        sub = [r for r in erows if r["teacher"] == t]
        mlp_e = sum(float(r["delta_frob_sq"]) for r in sub if r["group"] == "mlp")
        attn_e = sum(float(r["delta_frob_sq"]) for r in sub if r["group"] == "self_attn")
        mlp_p = sum(int(r["elements"]) for r in sub if r["group"] == "mlp")
        attn_p = sum(int(r["elements"]) for r in sub if r["group"] == "self_attn")
        tot_e = mlp_e + attn_e
        tot_p = mlp_p + attn_p
        ratio = (mlp_e / mlp_p) / (attn_e / attn_p)
        agg[t] = dict(
            mlp_share=100.0 * mlp_e / tot_e,
            attn_share=100.0 * attn_e / tot_e,
            mlp_param_share=100.0 * mlp_p / tot_p,
            attn_param_share=100.0 * attn_p / tot_p,
            ratio=ratio,
        )

    cats = ["Attention\n(13.4% wt)", "MLP\n(86.6% wt)"]
    x = np.arange(2)
    w = 0.30
    m_vals = [agg["math_teacher"]["attn_share"], agg["math_teacher"]["mlp_share"]]
    i_vals = [agg["if_teacher"]["attn_share"], agg["if_teacher"]["mlp_share"]]

    style_ax(ax3)
    ax3.bar(x - w / 2, m_vals, width=w, color=PAL["math"], label="RL-Math ΔW", zorder=3)
    ax3.bar(x + w / 2, i_vals, width=w, color=PAL["if"], label="RL-IF ΔW", zorder=3)
    ax3.plot([-0.36, 0.36], [agg["math_teacher"]["attn_param_share"]] * 2, color=PAL["ink"], ls="--", lw=1.0, zorder=4)
    ax3.plot([0.64, 1.36], [agg["math_teacher"]["mlp_param_share"]] * 2, color=PAL["ink"], ls="--", lw=1.0, zorder=4,
             label="Param Share")

    ax3.text(0 - w / 2 - 0.05, m_vals[0] + 2.5, f"{m_vals[0]:.1f}%", ha="center", fontsize=6.4, fontweight="bold", color=PAL["math"])
    ax3.text(0 + w / 2 + 0.06, i_vals[0] + 2.5, f"{i_vals[0]:.1f}%", ha="center", fontsize=6.4, fontweight="bold", color=PAL["if"])
    ax3.text(1 - w / 2 - 0.04, m_vals[1] + 3.0, f"{m_vals[1]:.1f}%", ha="center", fontsize=6.4, fontweight="bold", color=PAL["math"])
    ax3.text(1 + w / 2 + 0.05, i_vals[1] + 5.8, f"{i_vals[1]:.1f}%", ha="center", fontsize=6.4, fontweight="bold", color=PAL["if"])

    ax3.text(0.02, 50.0,
             f"MLP / Attn density:\n"
             f"Math: {agg['math_teacher']['ratio']:.2f}×, IF: {agg['if_teacher']['ratio']:.2f}×",
             fontsize=6.0, va="center", ha="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#f7f9fa", edgecolor="#cfd6da", lw=0.7))

    ax3.set_xticks(x)
    ax3.set_xticklabels(cats)
    ax3.set_xlabel("252 Block Projections")
    ax3.set_ylim(0, 128)
    ax3.set_ylabel("36-Layer ||ΔW||²_F Share (%)")
    ax3.set_title("(c) Teacher Update Energy", pad=6)
    ax3.legend(loc="upper left", fontsize=6.0, ncol=1, frameon=True)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    seen = {}
    for h, l in list(zip(h1, l1)) + list(zip(h2, l2)):
        if l not in seen:
            seen[l] = h
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=5, fontsize=7.0,
               bbox_to_anchor=(0.5, -0.05), columnspacing=0.95, handlelength=1.6, handletextpad=0.4)
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0), w_pad=1.55)
    save_fig(fig, "fig5_placement_and_energy")


def main() -> None:
    scores = load_scores()
    make_fig1_overview()
    make_fig2_budget()
    make_fig3_lr(scores)
    make_fig4_routing(scores)
    make_fig5_placement(scores)


if __name__ == "__main__":
    main()
