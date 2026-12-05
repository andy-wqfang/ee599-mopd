"""Exploratory replay summary. Read verified full Stage 1A exports on CPU."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


EOS = 128012
REPORT = Path(__file__).with_name("report.json")


def summarize(rows):
    eos_by_prompt = defaultdict(list)
    for row in rows:
        eos_by_prompt[row["id"]].append(math.exp(row["logp"]["<|im_end|>"]))
    return {
        "positions": len(rows),
        "trajectories": len(eos_by_prompt),
        "eos_above_close": sum(r["logp_close_minus_logp_eos"] < 0 for r in rows),
        "eos_ranks_first": sum(r["top5"][0]["token_id"] == EOS for r in rows),
        "archived_token_above_eos": sum(
            r["observed_next_logp"] > r["logp"]["<|im_end|>"] for r in rows
        ),
        "trajectory_mean_eos_probability": mean(map(mean, eos_by_prompt.values())),
    }


def draw_figure(outcomes, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = ["MixSFT", "RL-IF"]
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    for offset, key, label, color in [
        (0.16, "eos_above_close", "EOS more likely than close", "#226985"),
        (-0.16, "eos_ranks_first", "EOS ranks first overall", "#ad5529"),
    ]:
        counts = [outcomes[m]["later_nonterminal"][key] for m in models]
        bars = ax.barh([1 + offset, offset], counts, height=0.26, color=color, label=label)
        ax.bar_label(bars, padding=4, fontsize=10)
    ax.set(yticks=[1, 0], yticklabels=models, xlim=(0, 461), xticks=[0, 100, 200, 300, 400, 461])
    ax.set_xlabel("Sampled nonterminal positions (461 across 32 archived trajectories)")
    ax.set_title("EOS often outranked close but rarely ranked first", loc="left", fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.33), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.13, right=0.95, top=0.85, bottom=0.36)
    fig.text(0.13, 0.07, "Post hoc replay of historical Full C100 IF prefixes after position 2.",
             fontsize=9, color="#4d4d4d")
    with matplotlib.rc_context({"svg.fonttype": "none", "svg.hashsalt": "stage1a-full-replay"}):
        fig.savefig(destination, dpi=180, metadata={"Date": None} if destination.suffix == ".svg" else {})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="Also save the post hoc count figure")
    args = parser.parse_args()
    report = json.loads(REPORT.read_text())
    assert report["status"] == "complete" and report["mode"] == "full"
    outcomes = {}
    cohort = None
    for job in report["jobs"]:
        model = job["model"]
        if model not in {"MixSFT", "RL-IF"}:
            continue
        export = job["sources"]["ood.jsonl"]
        contents = Path(export["path"]).read_bytes()
        assert hashlib.sha256(contents).hexdigest() == export["sha256"]
        rows = [json.loads(line) for line in contents.splitlines()]
        identities = {(r["id"], r["completion_position"], r["observed_next_token_id"]) for r in rows}
        assert len(rows) == len(identities) == 512
        if cohort is not None:
            assert cohort == identities
        cohort = identities
        opening = [r for r in rows if r["completion_position"] == 2]
        later = [r for r in rows if r["completion_position"] > 2]
        nonterminal = [r for r in later if r["observed_next_token_id"] != EOS]
        assert all(r["completion_position"] + 1 == r["archived_response_tokens"]
                   for r in later if r["observed_next_token_id"] == EOS)
        outcomes[model] = {
            "opening": summarize(opening),
            "all_later": summarize(later),
            "later_nonterminal": summarize(nonterminal),
            "opening_argmax_close": sum(r["top5"][0]["token_id"] == 128003 for r in opening),
            "archived_opening_okay": sum(r["observed_next_token_id"] == 33413 for r in opening),
        }
    assert set(outcomes) == {"MixSFT", "RL-IF"}
    print(json.dumps(outcomes, indent=2))
    if args.figure:
        draw_figure(outcomes, args.figure)


if __name__ == "__main__":
    main()
