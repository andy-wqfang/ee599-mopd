#!/usr/bin/env python3
"""Summarize completed controller-exported Stage 1 probe results without writing to the exports."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean, median

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ("</think>", "Okay", "<|im_end|>")
KL_FIELDS = ("full_vocab_kl_teacher_to_target_nats", "teacher_top16_renormalized_kl_nats",
             "teacher_top16_teacher_mass", "teacher_top16_target_mass")
ARMS = ("unprefilled", "prefilled")
METRICS = ("content_ok", "exact_prefix_compliance", "strict_if_pass", "token_cap",
           "repetition_loop", "unparseable_proxy", "repetition_or_unparseable_proxy",
           "empty_extracted_answer", "unclosed_think", "orphan_think_close")
LABELS = {
    "mixsft": "MixSFT", "rl-if": "RL-IF", "rl-math": "RL-Math",
    "full-c000-seed29": "Full C000 (seed 29)", "lora-c000-seed29": "LoRA C000 (seed 29)",
    "lora-c100-seed29": "LoRA C100 (seed 29)",
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl_file(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def metric_mean(series):
    values = list(series)
    need(bool(values) and all(type(v) in (float, int) and math.isfinite(v) for v in values),
         "Expected nonempty finite numeric metric")
    return fmean(values)


def index_rows(rows, key):
    index = {}
    for row in rows:
        identity = key(row)
        need(identity not in index, f"Duplicate row: {identity}")
        index[identity] = row
    return index


def position_summary(rows, reference_names):
    result = {}
    for domain in sorted({r["domain"] for r in rows}):
        items = [r for r in rows if r["domain"] == domain]
        need(all(r["completion_position"] == 2 and set(r["reference_kl"]) == set(reference_names)
                 for r in items), "Unexpected position-2 offset or reference labels")
        result[domain] = {
            "prompts": len(items),
            "mean_logp_nats": {token: metric_mean(r["logp"][token] for r in items) for token in CONTROLS},
            "mean_entropy_nats": metric_mean(r["entropy_nats"] for r in items),
            "reference_means": {
                ref: {metric: metric_mean(r["reference_kl"][ref][metric] for r in items)
                      for metric in KL_FIELDS} for ref in reference_names},
        }
    return result


def ood_summary(rows, expected_ids, max_positions):
    by_prompt = defaultdict(list)
    for row in rows:
        by_prompt[str(row["id"])].append(row)
    need(set(by_prompt) == set(expected_ids) and bool(by_prompt), "OOD replay prompt set differs from manifest")
    result = {}
    for key, items in sorted(by_prompt.items()):
        items.sort(key=lambda r: r["completion_position"])
        offsets = [r["completion_position"] for r in items]
        total = items[0]["archived_response_tokens"]
        need(offsets[0] == 2 and offsets[-1] == total - 1 and len(set(offsets)) == len(offsets)
             and len(offsets) == min(max_positions, total - 2)
             and all(r["archived_response_tokens"] == total and r["archived_finish_reason"] ==
                     items[0]["archived_finish_reason"] for r in items),
             f"Inconsistent archived response replay for {key}")
        close = [r["logp"]["</think>"] for r in items]
        eos = [r["logp"]["<|im_end|>"] for r in items]
        margin = [a - b for a, b in zip(close, eos, strict=True)]
        need(all(math.isclose(v, r["logp_close_minus_logp_eos"], abs_tol=1e-6)
                 for v, r in zip(margin, items, strict=True)), f"Incorrect replay margin for {key}")
        result[key] = {
            "positions": len(items), "archived_response_tokens": total,
            "archived_finish_reason": items[0]["archived_finish_reason"],
            "mean_logp_close_nats": metric_mean(close), "mean_logp_eos_nats": metric_mean(eos),
            "mean_close_minus_eos_nats": metric_mean(margin),
            "first_close_minus_eos_nats": margin[0], "last_close_minus_eos_nats": margin[-1],
            "sampled_positions_eos_favored": sum(v < 0 for v in margin),
        }
    return {
        "prompts": len(result), "positions": len(rows),
        "mean_of_prompt_means_nats": metric_mean(r["mean_close_minus_eos_nats"] for r in result.values()),
        "median_of_prompt_means_nats": median(r["mean_close_minus_eos_nats"] for r in result.values()),
        "prompts_eos_favored_on_average": sum(r["mean_close_minus_eos_nats"] < 0 for r in result.values()),
        "by_prompt": result,
    }


def paired_summary(items, expected_ids):
    index = index_rows(items, lambda r: (str(r["id"]), r["arm"]))
    expected = {(key, arm) for key in expected_ids for arm in ARMS}
    need(set(index) == expected and bool(expected), "Prefill arms do not cover exactly the expected IF prompt IDs")
    for key in expected_ids:
        need(index[(key, ARMS[0])]["seed"] == index[(key, ARMS[1])]["seed"],
             f"Prefill arms use different seeds for {key}")
    metrics = {}
    for metric in METRICS:
        pairs = [tuple(index[(key, arm)][metric] for arm in ARMS) for key in expected_ids]
        need(all(type(value) is bool or value is None for pair in pairs for value in pair),
             f"Unsupported prefill metric type for {metric}")
        known = [(a, b) for a, b in pairs if a is not None and b is not None]
        a_only, b_only = sum(a and not b for a, b in known), sum(b and not a for a, b in known)
        both = sum(a and b for a, b in known)
        total = len(expected_ids)
        metrics[metric] = {
            "paired_denominator": total, "scored_pairs": len(known),
            "unprefilled_only": a_only, "prefilled_only": b_only, "both_true": both,
            "unprefilled_true_in_scored_pairs": a_only + both, "prefilled_true_in_scored_pairs": b_only + both,
            "paired_rate_delta_prefilled_minus_unprefilled": (b_only - a_only) / total
            if len(known) == total else None,
        }
    return metrics


def option(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def run_sources(state, job):
    # Match the actual launched job, without requiring the template's CU estimate.
    ledger = json_file(state / "ledger.json")
    need(all(ledger["job"][key] == job[key] for key in ("job_id", "argv", "run_dir", "cwd")),
         "Accepted queue differs from job controller actually launched")
    receipt = json_file(state / "receipt.json")
    need(receipt["job_id"] == job["job_id"] and receipt["attempt"] == ledger["attempt"]
         and receipt["phase"] == "finished" and receipt["returncode"] == 0
         and not receipt.get("stop_reason") and not receipt.get("error"), "No matching successful controller receipt")
    indexed = {entry["path"]: entry["bytes"] for entry in receipt["metadata"]}
    sources = {}
    for name in job["metadata"]:
        if name not in indexed:
            continue
        path = state / "metadata" / name
        need(path.is_file() and path.stat().st_size == indexed[name], f"Missing or incomplete export: {name}")
        sources[name] = {"path": str(path.resolve()), "sha256": sha256(path)}
    return {name: Path(value["path"]) for name, value in sources.items()}, sources


def analyze_job(state, job, mode, data, data_path):
    jid = job["job_id"]
    family, _, slug = jid.split("-", maxsplit=2)
    paths, provenance = run_sources(state / jid, job)
    manifest, completion = (json_file(paths[name]) for name in ("manifest.json", "summary.json"))
    need(completion["status"] == "complete", "Result summary is not complete")
    expected_data = f"data/{data_path.name}"
    need(option(job["argv"], "--data") == expected_data and manifest["data"] == expected_data
         and manifest["data_sha256"] == sha256(data_path), f"Dataset differs from pinned {mode} screen")
    output = {"job_id": jid, "model": LABELS[slug], "runtime": manifest["runtime"], "sources": provenance}
    if family == "stage1a":
        items = jsonl_file(paths["position2.jsonl"])
        rows = index_rows(items, lambda r: str(r["id"]))
        need(set(rows) == set(data) and len(rows) == manifest["prompt_count"] == completion["position2_rows"]
             and all(r["domain"] == data[key] and r["model"] == manifest["model"] for key, r in rows.items()),
             "Position-2 rows differ from expected screen membership or count")
        argv = job["argv"]
        model_label = option(argv, "--model")
        references = {argv[index + 1] for index, value in enumerate(argv) if value == "--reference"}
        need(manifest["model"] == model_label and set(manifest["references"]) == references,
             "Probe model or teacher reference labels differ from the submitted job")
        output["position2"] = position_summary(items, sorted(references))
        if "--ood-responses" in job["argv"]:
            source = manifest["ood"]
            replay = jsonl_file(paths["ood.jsonl"])
            requested_responses = int(option(argv, "--ood-max-responses", 16))
            requested_positions = int(option(argv, "--ood-positions-per-response", 16))
            need(len(set(source["selected_ids"])) == len(source["selected_ids"]) ==
                 completion["ood_responses"] == min(requested_responses, source["eligible"]) and
                 all(data.get(str(key)) == "if" for key in source["selected_ids"]) and
                 source["requested_positions_per_response"] == requested_positions and
                 source["seed"] == int(option(argv, "--seed", 1701)) and
                 len(replay) == completion["ood_rows"] and
                 manifest["ood"]["path"] == option(job["argv"], "--ood-responses") and
                 all(r["model"] == manifest["model"] for r in replay),
                 "Replay output differs from manifest or summary")
            output["ood"] = ood_summary(replay, source["selected_ids"], source["requested_positions_per_response"])
            output["ood"]["archived_file_sha256"] = source["sha256"]
            output["ood"]["eligible_responses"] = source["eligible"]
            output["ood"]["replay_index"] = sorted(
                (str(r["id"]), r["completion_position"], r["observed_next_token_id"]) for r in replay)
        else:
            need(not completion["ood_rows"] and "ood.jsonl" not in paths, "Unexpected OOD replay")
    else:
        scored = jsonl_file(paths["scored_responses.jsonl"])
        raw = index_rows(jsonl_file(paths["raw_responses.jsonl"]), lambda r: (r["id"], r["arm"]))
        need(len(raw) == len(scored)
             and all(all(r.get(k) == v for k, v in raw[(r["id"], r["arm"])].items()) for r in scored),
             "Graded responses do not preserve raw generated records")
        expected_ids = sorted(key for key, domain in data.items() if domain == "if")
        need(len(expected_ids) == manifest["pairs"] == completion["pairs"],
             "Unexpected paired IF denominator")
        scores = paired_summary(scored, expected_ids)
        need(all(all(completion["metrics"][metric][key] == value for key, value in row.items()
                     if not key.endswith("_true_in_scored_pairs"))
                 for metric, row in scores.items()), "Recomputed prefill metrics differ from original summary")
        output["prefill"] = scores
        output["decoder"] = manifest["decoder"]
        output["screen_pairs"] = len(expected_ids)
    return output


def replay_comparison(jobs):
    by_name = {job["model"]: job["ood"] for job in jobs if "ood" in job}
    if set(by_name) != {"MixSFT", "RL-IF"}:
        return None
    mix, teacher = by_name["MixSFT"], by_name["RL-IF"]
    need(mix["archived_file_sha256"] == teacher["archived_file_sha256"]
         and mix["replay_index"] == teacher["replay_index"], "OOD models did not score the same saved positions")
    delta = {key: teacher["by_prompt"][key]["mean_close_minus_eos_nats"] - row["mean_close_minus_eos_nats"]
             for key, row in mix["by_prompt"].items()}
    return {"prompts": len(delta), "mean_rl_if_minus_mixsft_margin_nats": metric_mean(delta.values()),
            "median_rl_if_minus_mixsft_margin_nats": median(delta.values()),
            "by_prompt_margin_delta_nats": delta}


def markdown(report):
    kind = report["mode"].title()
    lines = [f"# Stage 1 {kind} analysis", "",
             f"Coverage: {len(report['jobs'])}/{report['expected_jobs']} queued jobs with complete checked exports.", ""]
    if report["mode"] == "pilot":
        lines += ["Pilot only. These results are excluded from full-screen summaries.", ""]
    if report["excluded_jobs"]:
        lines += ["## Missing or invalid exports", ""] + [
            f"- `{key}` — {value}" for key, value in report["excluded_jobs"].items()] + [""]
    probes = [job for job in report["jobs"] if "position2" in job]
    if probes:
        lines += ["## Position 2", "",
                  "Prompt means in nats after the exact open-think prefix.", "",
                  "| Model | Domain | Prompts | log p(close) | log p(Okay) | log p(EOS) | Entropy |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for job in probes:
            for domain, row in job["position2"].items():
                lps = [row["mean_logp_nats"][token] for token in CONTROLS]
                lines.append(f"| {job['model']} | {domain} | {row['prompts']} | " +
                             " | ".join(f"{x:.3f}" for x in [*lps, row["mean_entropy_nats"]]) + " |")
        lines += ["", "### Teacher-to-target KL", "",
                  "Full-vocabulary KL and teacher-top-16 renormalized KL are distinct. The masses show how much "
                  "of each original distribution lies on the teacher's selected support.", "",
                  "| Target | Domain | Teacher | Prompts | Full KL (nats) | Renormalized top-16 KL (nats) | Teacher mass | Target mass |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for job in probes:
            for domain, row in job["position2"].items():
                for ref, values in row["reference_means"].items():
                    lines.append(f"| {job['model']} | {domain} | {ref} | {row['prompts']} | " +
                                 " | ".join(f"{values[key]:.4f}" for key in KL_FIELDS) + " |")
        lines.append("")
    replay = [job for job in probes if "ood" in job]
    if replay:
        lines += ["## Archived unclosed-think replay", "",
                  "Margin is log p(close) minus log p(EOS). Negative values favor EOS over close, "
                  "not necessarily over every token. Each prompt contributes one mean over its sampled positions. "
                  "Positions are repeated observations within trajectories, not independent examples. "
                  "This replay does not establish the teacher's training distribution.", "",
                  "| Model | Prompts | Positions | Mean prompt margin (nats) | Median prompt margin (nats) | Mean favors EOS (prompts) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for job in replay:
            row = job["ood"]
            lines.append(f"| {job['model']} | {row['prompts']} | {row['positions']} | "
                         f"{row['mean_of_prompt_means_nats']:.3f} | {row['median_of_prompt_means_nats']:.3f} | "
                         f"{row['prompts_eos_favored_on_average']}/{row['prompts']} |")
        compare = report["replay_comparison"]
        if compare:
            lines += ["", f"Matched RL-IF minus MixSFT margin across {compare['prompts']} prompts: "
                      f"{compare['mean_rl_if_minus_mixsft_margin_nats']:+.3f} nats on average."]
        lines += ["", "Per-prompt margin and endpoint summaries are in the JSON report.", ""]
    prefill = [job for job in report["jobs"] if "prefill" in job]
    if prefill:
        lines += ["## Paired IF prefix-prefill", "",
                  "Delta is prefilled minus unprefilled in percentage points. Protocol compliance includes the "
                  "injected prefix. Repetition and unparseable flags are diagnostic, not official grading.", "",
                  "| Model | Metric | Scored / expected pairs | Unprefilled | Prefilled | Control only | Treatment only | Delta (pp) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for job in prefill:
            for metric, row in job["prefill"].items():
                n, total = row["scored_pairs"], row["paired_denominator"]
                delta = row["paired_rate_delta_prefilled_minus_unprefilled"]
                delta_label = "withheld" if delta is None else f"{100 * delta:+.1f}"
                lines.append(f"| {job['model']} | {metric} | {n}/{total} | "
                             f"{row['unprefilled_true_in_scored_pairs']}/{n} | {row['prefilled_true_in_scored_pairs']}/{n} | "
                             f"{row['unprefilled_only']} | {row['prefilled_only']} | {delta_label} |")
        lines.append("")
    lines += ["The original exported raw responses, IDs, and trajectories are left unchanged. "
              "The JSON report records their paths and hashes.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--queue", type=Path, action="append", help="Override with one or more exact controller queues")
    parser.add_argument("--output", type=Path, required=True, help="New directory for report.md and report.json")
    parser.add_argument("--allow-pilot", action="store_true", help="Select the pilot cohort instead of the full screen")
    parser.add_argument("--allow-incomplete", action="store_true", help="List missing/invalid jobs and analyze only verified jobs")
    args = parser.parse_args()
    mode = "pilot" if args.allow_pilot else "full"
    queue_paths = args.queue or [ROOT / "host/queues" / f"stage1{family}-{mode}.json" for family in "ab"]
    jobs = [job for path in queue_paths for job in json_file(path)]
    looked_up = set()
    for job in jobs:
        jid = job["job_id"]
        match = re.fullmatch(rf"stage1[ab]-{mode}-(.+)", jid)
        if not match or match.group(1) not in LABELS or jid in looked_up:
            parser.error(f"Unexpected or duplicated job {jid!r} for {mode} analysis; pilot/full cannot be mixed")
        looked_up.add(jid)
    if not jobs:
        parser.error("No jobs in the selected queue(s)")
    data_path = ROOT / "data" / ("stage1-pilot.jsonl" if mode == "pilot" else "screen.jsonl")
    data = {str(row["id"]): row["domain"] for row in jsonl_file(data_path)}
    found, excluded = [], {}
    for job in jobs:
        try:
            found.append(analyze_job(args.state_dir, job, mode, data, data_path))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            excluded[job["job_id"]] = str(exc)
    if excluded and not args.allow_incomplete:
        parser.error(f"Missing or invalid controller exports: {json.dumps(excluded)}")
    if not found:
        parser.error("No verified completed Stage 1 exports")
    try:
        compared = replay_comparison(found)
    except ValueError as exc:
        parser.error(str(exc))
    # The detailed trajectory records remain in the untouched source exports.
    for job in found:
        if "ood" in job:
            del job["ood"]["replay_index"]
    report = {"mode": mode, "status": "partial" if excluded else "complete",
              "expected_jobs": len(jobs), "jobs": found, "excluded_jobs": excluded,
              "queue_paths": [str(p.resolve()) for p in queue_paths], "screen_sha256": sha256(data_path),
              "replay_comparison": compared}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "report.md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
