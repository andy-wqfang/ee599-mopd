#!/usr/bin/env python3
"""Build a verified, local-only C100 readout. Does not open sealed data or call GPUs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

RUN = "full-C100-lr1e6-seed29"
PREFIX = [128002, 198, 128003]
DOMAINS = ("math", "if")
METADATA = ("resolved_config.json", "status.json", "training.jsonl", "rollouts.jsonl",
            "fixed_probe_manifest.json", "supervisor.jsonl")
UNIT = 1024**3


def need(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def identity(path):
    with path.open("rb") as stream:
        result = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": result}


def terminal(state, job, required):
    ledger_path, receipt_path = (state / job["job_id"] / name for name in ("ledger.json", "receipt.json"))
    ledger, receipt = load(ledger_path), load(receipt_path)
    need(ledger["job"] == job and ledger["session"] == "ee599-gpu" and ledger["state"] == "success"
         and receipt["job_id"] == job["job_id"] and receipt["attempt"] == ledger["attempt"]
         and receipt["phase"] == "finished" and receipt["returncode"] == 0
         and receipt.get("stop_reason") is None and receipt.get("error") is None,
         f"Missing matching successful receipt: {job['job_id']}")
    evidence = [ledger_path, receipt_path]
    directory = ledger_path.parent / "metadata"
    sizes = {row["path"]: row["bytes"] for row in receipt["metadata"]}
    for name in required:
        path = directory / name
        need(path.is_file() and path.stat().st_size == sizes.get(name), f"Missing verified export: {path}")
        evidence.append(path)
    return directory, receipt, evidence


def verify_full_backup():
    import scripts.validate_run as validate
    from scripts.train import resolve_config

    logs = ROOT / "host-logs"
    queue_path = logs / "stage2-h1-full-c100-lr1e6.queue.json"
    end_path = logs / "stage2-h1-full-c100-end-to-end.json"
    end = load(end_path)
    need(end.get("backup_verified") is True and end.get("outcome") == "complete_verified_backup"
         and end.get("exit_code") == 0 and end.get("run_id") == RUN and end.get("session") == "ee599-gpu",
         "End-to-end backup is not verified; do not generate the final readout")
    jobs = load(queue_path)
    need([j["job_id"] for j in jobs] == ["train-" + RUN.lower(), "pack-" + RUN.lower()],
         "Unexpected H1 C100 queue IDs")
    train, train_receipt, train_source = terminal(logs / "controller", jobs[0], METADATA)
    pack, pack_receipt, pack_source = terminal(logs / "controller", jobs[1],
                                               ("final-eval-archive.json", "resolved_config.json", "status.json"))
    config_path = ROOT / "configs" / "stage2-a10040-cpu" / f"{RUN}.json"
    model_lock = ROOT / "configs" / "model-lock.json"
    roster = config_path.parent / "roster.json"
    roster_row = next(row for row in load(roster)["runs"] if row["run_id"] == RUN)
    need(roster_row["config"] == config_path.name and roster_row["sha256"] == identity(config_path)["sha256"],
         "Configuration hash not in frozen roster")
    config = load(train / "resolved_config.json")
    status = load(train / "status.json")
    need(config == resolve_config(load(config_path)) and config["seed"] == 29
         and config["parameterization"] == "full" and config["training"]["lr"] == 1e-6
         and config["max_rollout_batches"] == 8 and config["training"]["rollout_batch_size"] == 32
         and config["optimizer_updates_per_rollout"] == 4
         and config["mechanisms"] == {"token_share_balancing": True, "gap_following": False, "reward_refresh": False},
         "Unmatched H1 C100 config")
    need(status["status"] == "complete" and status["completed_rollout_batches"] == 8
         and status["optimizer_steps"] == 32 and status["partial_batch"] is None
         and status["evaluation_performed"] is False and status["accuracy_claim"] is None,
         "Missing terminal training status")
    checkpoint_dir = ROOT / "checkpoints" / RUN
    raw_pack_path = pack / "final-eval-archive.json"
    local_pack_path = checkpoint_dir / "final-eval-archive.json"
    download_path = checkpoint_dir / "final-eval-download.json"
    archive_path = checkpoint_dir / "final-eval.delta.gz"
    backup, raw_pack, download = end["verified_backup"], load(raw_pack_path), load(download_path)
    pack_identity = identity(raw_pack_path)
    need(raw_pack["run_id"] == RUN and raw_pack["parameterization"] == "full"
         and raw_pack["exact_resume_supported"] is False and raw_pack["checkpoint_relative_path"] == "checkpoints/final"
         and raw_pack["base"]["model_lock_sha256"] == identity(model_lock)["sha256"]
         and raw_pack["base"]["revision"] == config["model_revisions"]["student"]
         and raw_pack["checkpoint_identity"]["completed_rollout_batches"] == 8
         and raw_pack["checkpoint_identity"]["optimizer_steps"] == 32
         and raw_pack["checkpoint_identity"]["student_sha256"] == status["final_student_sha256"]
         and all(raw_pack["run_metadata_sha256"][name] == identity(train / name)["sha256"] == identity(pack / name)["sha256"]
                 for name in ("resolved_config.json", "status.json")),
         "Pack does not bind the same source run, config and checkpoint")
    archive = {**identity(archive_path), "name": archive_path.name}
    need(identity(local_pack_path) == pack_identity and download["status"] == "verified"
         and download["run_id"] == RUN and download["session"] == "ee599-gpu"
         and download["archive"] == backup["archive"] == raw_pack["archive"] == archive
         and download["pack_receipt"] == {**pack_identity, "name": local_pack_path.name}
         and backup["pack_receipt_sha256"] == pack_identity["sha256"]
         and download["verified_reconstruction_files_in_pack_receipt"] == len(raw_pack["reconstructed_files"]),
         "Local compressed delta or source receipts failed independent identity check")
    input_train, input_dev = (ROOT / "data" / f"{name}.jsonl" for name in ("train", "dev"))
    data_manifest = ROOT / "data" / "manifest.json"
    pins = load(data_manifest)["files"]
    sha_train, sha_dev = (identity(path)["sha256"] for path in (input_train, input_dev))
    need(sha_train == status["train_file_sha256"] == pins["train.jsonl"]["sha256"]
         and sha_dev == pins["dev.jsonl"]["sha256"], "Unmatched frozen data")
    events = rows(train / "training.jsonl")
    need(all(event["run_id"] == RUN for event in events), "Cross-run event contamination")
    runtime = validate.runtime_identity(status, config)
    schedule = validate.check_training(train, config, input_train, status["teacher_by_prompt_domain"], events, status)
    probe = validate.check_probe(train, config, input_train, events, status["teacher_by_prompt_domain"], input_dev, sha_dev)
    need(probe["questions"] == 32 and probe["boundaries"] == 9, "Unexpected fixed probe coverage")
    sources = train_source + pack_source + [queue_path, end_path, config_path, roster, model_lock, local_pack_path,
                                            download_path, archive_path, input_train, input_dev, data_manifest,
                                            Path(__file__).resolve(), ROOT / "scripts/validate_run.py",
                                            ROOT / "analysis/stage2-pilot/RESTART-CHECK.md",
                                            ROOT / "analysis/stage2-pilot/restart-raw-comparison.json"]
    return train, train_receipt, pack_receipt, download, archive, end, runtime, schedule, sources


def summarize(train, batch_count):
    st = load(train / "status.json")
    raw, events, supervisor = (rows(train / name) for name in ("rollouts.jsonl", "training.jsonl", "supervisor.jsonl"))
    need(st["completed_rollout_batches"] == batch_count and st["optimizer_steps"] == 4 * batch_count
         and st["partial_batch"] is None and st["status"] == "complete"
         and len(raw) == 32 * batch_count and len({r["rollout_id"] for r in raw}) == len(raw),
         "Incomplete status, duplicated or missing raw trajectories")
    need({r["batch"] for r in raw} == set(range(batch_count)) and
         all(r["domain"] in DOMAINS and r["termination"] in {"eos", "token_cap"}
             and r["response_tokens"] == len(r["generated_token_ids"])
             and r["teacher"] == st["teacher_by_prompt_domain"][r["domain"]] for r in raw),
         "Invalid trajectory routing, domain, token accounting or termination")
    steps = [e for e in events if e["event"] == "optimizer_step"]
    probes = [e for e in events if e["event"] == "fixed_position2_probe"]
    need([e["optimizer_step"] for e in steps] == list(range(1, 4 * batch_count + 1)) and
         [e["batch"] for e in probes] == list(range(-1, batch_count)), "Invalid optimizer or probe coverage")
    begins = {e["batch"]: e for e in events if e["event"] == "rollout_batch_start"}
    ends = {e["batch"]: e for e in events if e["event"] == "rollout_batch_complete"}
    phases = [e for e in events if e["event"] == "phase"]
    finish = [e for e in events if e["event"] == "run_finished"]
    need(len(finish) == 1 and finish[0]["return_code"] == 0
         and all(e["success"] is True for e in phases) and supervisor[-1]["trainer_returncode"] == 0,
         "Missing successful trainer lifecycle")

    batch_rollouts = defaultdict(list)
    for r in raw:
        batch_rollouts[r["batch"], r["domain"]].append(r)
    batches = []
    for batch in range(batch_count):
        block = {"batch": batch, "seconds": ends[batch]["elapsed_seconds"] - begins[batch]["elapsed_seconds"]}
        for domain in DOMAINS:
            items = batch_rollouts[batch, domain]
            need(len(items) == 16, "Every batch must contain 16 raw trajectories per domain")
            first3 = [r["generated_token_ids"][:3] for r in items]
            finish_reasons = Counter(r["termination"] for r in items)
            block[domain] = {"n": len(items), "eos": finish_reasons["eos"], "token_cap": finish_reasons["token_cap"],
                             "empty_think_first3": sum(tok == PREFIX for tok in first3),
                             "generated_tokens": sum(r["response_tokens"] for r in items)}
        need(ends[batch]["generated_tokens"] == sum(block[d]["generated_tokens"] for d in DOMAINS),
             "Raw token totals disagree with terminal event")
        batches.append(block)
    sums = {d: {k: sum(x[d][k] for x in batches) for k in batches[0][d]} for d in DOMAINS}

    fixed = []
    fixed_metrics = ("log_p_think_close", "teacher_top16_kl_nats", "teacher_top16_plus_tail_kl_nats")
    for probe in probes:
        item = {"batch": probe["batch"]}
        for domain in DOMAINS:
            agg = probe["domains"][domain]
            need(agg["n"] == 16 and agg["teacher"] == st["teacher_by_prompt_domain"][domain],
                 "Unmatched fixed probe domain")
            values = [math.exp(r["log_p_think_close"]) for r in probe["rows"] if r["domain"] == domain]
            need(len(values) == 16, "Missing fixed-probe prompt values")
            item[domain] = {"n": 16, "close_geomean_probability": math.exp(agg["log_p_think_close"]),
                            "close_probability_min": min(values), "close_probability_max": max(values),
                            "close_probability_above_half_n": sum(p > .5 for p in values),
                            **{key: agg[key] for key in fixed_metrics}}
        fixed.append(item)

    opt = []
    for step in steps:
        item = {k: step[k] for k in ("optimizer_step", "batch", "gradient_norm", "gradient_clipped")}
        for domain in DOMAINS:
            chosen = [r for r in step["samples"] if r["domain"] == domain]
            need(len(chosen) == 4, "Each optimizer minibatch needs four samples per domain")
            item[domain] = {"n": len(chosen),
                            "mean_clip_fraction": mean(r["clip_fraction"] for r in chosen),
                            "mean_signed_candidate_proxy": mean(r["candidate_log_ratio_sum_proxy"] for r in chosen),
                            "max_abs_sample_candidate_proxy": max(abs(r["candidate_log_ratio_sum_proxy"]) for r in chosen),
                            "max_sample_ratio": max(r["ratio_max"] for r in chosen)}
        opt.append(item)
    memory = {"cuda_peak_allocated_gib": max(e["peak_allocated_gib"] for e in phases),
              "cuda_peak_reserved_gib": max(e["peak_reserved_gib"] for e in phases)}
    group_name = "/var/colab/cgroup/jupyter-children"
    cgroups = [e["cgroup_memory"][group_name] for e in supervisor if group_name in e.get("cgroup_memory", {})]
    if cgroups:
        memory["runtime_cgroup"] = {"limit_gib": cgroups[0]["max_bytes"] / UNIT,
                                    "lifetime_peak_gib": max(e["peak_bytes"] for e in cgroups) / UNIT,
                                    "highest_sampled_anon_gib": max(e["anon_bytes"] for e in cgroups) / UNIT,
                                    "event_delta": {k: cgroups[-1]["events"][k] - cgroups[0]["events"][k]
                                                    for k in ("max", "oom", "oom_kill")}}
    phase_seconds = Counter()
    for event in phases:
        name = event["phase"]
        if name == "generation":
            name += "_" + event["domain"]
        phase_seconds[name] += event["seconds"]
    return raw, {"batches": batches, "rollout_totals": sums, "fixed_probe": fixed, "optimizer": opt,
                 "gradient_clipped_steps": sum(row["gradient_clipped"] for row in opt),
                 "max_gradient_norm": max(row["gradient_norm"] for row in opt),
                 "trainer_seconds": finish[0]["elapsed_seconds"], "phase_seconds": dict(phase_seconds), "memory": memory}


def compare_restart(full_raw, state):
    # The resource pilot's controller ID intentionally omitted seed and batch labels.
    pilot_raw_path = state / "train-pilot-full-c100-lr1e6/metadata/rollouts.jsonl"
    pilot_raw = rows(pilot_raw_path)
    full_first = [row for row in full_raw if row["batch"] < 2]
    key = lambda r: (r["batch"], str(r["id"]), r["domain"], r["rollout_id"])
    need(len(pilot_raw) == len(full_first) == 64 and list(map(key, pilot_raw)) == list(map(key, full_first)),
         "Restart comparison does not match the resource-pilot schedule")
    counts = {}
    for batch in (0, 1):
        result = {d: {"n": 0, "exact_token_sequence_matches": 0, "length_or_termination_differences": 0} for d in DOMAINS}
        for earlier, later in zip(pilot_raw, full_first, strict=True):
            if later["batch"] != batch:
                continue
            agg = result[later["domain"]]
            agg["n"] += 1
            agg["exact_token_sequence_matches"] += earlier["generated_token_ids"] == later["generated_token_ids"]
            agg["length_or_termination_differences"] += ((earlier["response_tokens"], earlier["termination"]) !=
                                                          (later["response_tokens"], later["termination"]))
        counts[batch] = result
    return counts, pilot_raw_path


def markdown(metrics):
    data = metrics["rollout_totals"]
    opt, fixed = metrics["optimizer"], metrics["fixed_probe"]
    step2 = opt[1]
    fs0, fs1 = fixed[0]["if"], fixed[-1]["if"]
    trough = min(fixed, key=lambda row: row["if"]["close_geomean_probability"])
    passed_clip = {domain: .15 <= step2[domain]["mean_clip_fraction"] <= .25 for domain in DOMAINS}
    passed_proxy = {domain: abs(step2[domain]["mean_signed_candidate_proxy"]) < 1 for domain in DOMAINS}
    pct = lambda p: f"{100*p:.6f}%"
    state = "inside" if all(passed_clip.values()) else "outside in at least one domain"
    target = "within both domain-mean bounds" if all(passed_proxy.values()) else "beyond the bound in at least one domain"
    archive = metrics["archive"]
    h1 = ("All observed IF training rollouts opened with the expected prefix; this is not dev compliance."
          if data["if"]["empty_think_first3"] == 128 else
          "Not all observed IF training rollouts began with the expected prefix. The mismatches are shown by batch.")
    lines = [
        "# First complete eight-batch H1 cell — Full C100 1e-6, seed 29",
        "",
        f"**Verified training and local checkpoint backup.** The A100 run completed **8 batches, 32 optimizer "
        f"steps, and 256 raw training rollouts**, 128 per domain. The verified evaluation delta is "
        f"**{archive['bytes']:,} bytes**, SHA-256 `{archive['sha256']}`. It contains weights, not exact-resume state. "
        f"The end-to-end backup was verified at {metrics['backup_verified_utc']}. "
        "No dev accuracy or sealed-test result is claimed.",
        "",
        "[Machine summary](summary.json) · [Evidence inventory](evidence-sha256.json) · "
        "[End-to-end receipt](../../host-logs/stage2-h1-full-c100-end-to-end.json) · "
        "[Download receipt](../../checkpoints/full-C100-lr1e6-seed29/final-eval-download.json) · "
        "[Restart check](../stage2-pilot/RESTART-CHECK.md)",
        "",
        "## Prefix and length behavior during training",
        "",
        "The IF count is an exact match to the first three generated token IDs `[128002, 198, 128003]`. "
        "It counts the opening transition only, not complete protocol compliance, grading, or an independent test. "
        "Raw EOS and token-cap counts use the trainer termination field.",
        "",
        "| Batch | IF starts with empty think | IF EOS / cap | Math EOS / cap | Generated tokens | Trainer batch wall |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics["batches"]:
        math_r, if_r = row["math"], row["if"]
        lines += [f"| {row['batch']} | {if_r['empty_think_first3']}/16 | {if_r['eos']} / {if_r['token_cap']} | "
                  f"{math_r['eos']} / {math_r['token_cap']} | "
                  f"{math_r['generated_tokens'] + if_r['generated_tokens']:,} | {row['seconds']:.1f} s |"]
    f, m = data["if"], data["math"]
    lines += [f"| Total | {f['empty_think_first3']}/128 | {f['eos']} / {f['token_cap']} | "
              f"{m['eos']} / {m['token_cap']} | {f['generated_tokens'] + m['generated_tokens']:,} | "
              f"{sum(r['seconds'] for r in metrics['batches']):.1f} s |",
              "", h1, "",
              "## Fixed diagnostic on separate development prompts",
              "",
              "The same 16 IF and 16 math development contexts were probed at initialization and after every batch. "
              "These are logit-only measurements under a fixed supplied prefix, not free-generation dev results. "
              "Geometric mean p(close) is exp(mean log p), not an argmax rate or counts of generated closures. "
              "The two KL columns are teacher-to-student, one renormalized on top-16 and one with the omitted mass "
              "as a residual bucket. **Neither is full-vocabulary KL or old-to-new policy KL.**",
              "",
              "| Boundary | Fixed IF p(close), geometric mean | Prompt min–max | p(close) > 0.5 | "
              "IF renormalized top-16 KL | IF top-16+tail KL |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in fixed:
        f = row["if"]
        label = "Initial" if row["batch"] < 0 else f"After batch {row['batch']}"
        lines += [f"| {label} | {pct(f['close_geomean_probability'])} | "
                  f"{pct(f['close_probability_min'])}–{pct(f['close_probability_max'])} | "
                  f"{f['close_probability_above_half_n']}/16 | {f['teacher_top16_kl_nats']:.5f} | "
                  f"{f['teacher_top16_plus_tail_kl_nats']:.5f} |"]
    lines += ["", f"Fixed IF geometric-mean p(close) moved from {pct(fs0['close_geomean_probability'])} "
              f"to {pct(fs1['close_geomean_probability'])}, reaching a low of "
              f"{pct(trough['if']['close_geomean_probability'])} at boundary {trough['batch']}. "
              "See the machine summary for paired math probe values. "
              "The minimum and maximum are observed fixed-prompt values, not confidence bounds. Above 0.5 "
              "guarantees argmax but below 0.5 does not rule it out. The monitored contexts overlap the "
              "planned dev selection split and should be disclosed.",
              "",
              "## Step-2 prediction and subsequent drift",
              "",
              "Clip and signed proxy values average the four optimizer samples in each domain at that step. "
              "The signed candidate-log-ratio-sum statistic can cancel across samples. It is not a KL divergence. "
              "The sample maximum below reports the largest absolute proxy without cancellation.",
              "",
              "| Step | Math mean clip | IF mean clip | Math mean signed proxy | IF mean signed proxy | "
              "Math / IF max abs sample proxy | Gradient norm |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in opt:
        k = row["optimizer_step"]
        if k not in (1, 2, 4, 8, 12, 16, 20, 24, 28, 32):
            continue
        m, f = row["math"], row["if"]
        lines += [f"| {k} | {m['mean_clip_fraction']:.3f} | {f['mean_clip_fraction']:.3f} | "
                  f"{m['mean_signed_candidate_proxy']:+.3f} | {f['mean_signed_candidate_proxy']:+.3f} | "
                  f"{m['max_abs_sample_candidate_proxy']:.3f} / {f['max_abs_sample_candidate_proxy']:.3f} | "
                  f"{row['gradient_norm']:.3f} |"]
    lines += ["",
              f"At Step 2 the logged mean clip was {state} the predicted 0.15–0.25 band, and the signed proxy was "
              f"{target} for |mean| < 1. These are the prespecified early diagnostics only. "
              "The H1 requirements of ≥30/32 and ≥120/128 **generated dev** prefix compliance and restored "
              "math/IF content accuracy remain untested. A stable early step does not establish full-run stability.",
              ""]
    for d in DOMAINS:
        max_clip = max(opt[2:], key=lambda r: r[d]["mean_clip_fraction"])
        max_proxy = max(opt[2:], key=lambda r: abs(r[d]["mean_signed_candidate_proxy"]))
        sample = max(opt[2:], key=lambda r: r[d]["max_abs_sample_candidate_proxy"])
        above_clip = sum(r[d]["mean_clip_fraction"] > .25 for r in opt[2:])
        above_proxy = sum(abs(r[d]["mean_signed_candidate_proxy"]) >= 1 for r in opt[2:])
        clamp = sum(r[d]["max_sample_ratio"] >= math.exp(20) * .999 for r in opt)
        lines += [f"- {d.upper()} after Step 2 — mean clip above 0.25 on {above_clip}/{len(opt)-2} steps, "
                  f"|mean proxy| ≥ 1 on {above_proxy}/{len(opt)-2}; peak mean clip {max_clip[d]['mean_clip_fraction']:.3f} at step "
                  f"{max_clip['optimizer_step']}; largest-magnitude domain mean signed proxy "
                  f"{max_proxy[d]['mean_signed_candidate_proxy']:+.3f} at step {max_proxy['optimizer_step']}; "
                  f"largest abs sample proxy {sample[d]['max_abs_sample_candidate_proxy']:.3f} at step "
                  f"{sample['optimizer_step']}. At least one sample ratio reached the exp(20) clamp "
                  f"on {clamp}/{len(opt)} steps overall."]
    lines += ["", f"Gradients triggered clipping on **{metrics['gradient_clipped_steps']}/32** updates; "
              f"maximum logged pre-clip norm {metrics['max_gradient_norm']:.3f}.",
              "",
              "## Resource and backup measurements",
              "",
              "| Measurement | Observed |", "| --- | ---: |"]
    motion = metrics["timing"]
    mem = metrics["memory"]
    for label, value in (
        ("Trainer wall", f"{metrics['trainer_seconds']:.2f} s"),
        ("Training wrapper elapsed", f"{motion['train_wrapper_seconds']} s"),
        ("Train wrapper finish to pack wrapper start", f"{motion['handoff_seconds']:.2f} s"),
        ("Pack wrapper including round-trip verification", f"{motion['pack_wrapper_seconds']} s"),
        ("Pack wrapper finish to verified local file", f"{motion['backup_window_seconds']:.2f} s"),
        ("Training wrapper start to backup verification", f"{motion['end_to_end_seconds']:.2f} s "
         f"({motion['end_to_end_seconds']/60:.2f} min)"),
        ("Math / IF generation phase wall sums", f"{metrics['phase_seconds']['generation_math']:.2f} / "
         f"{metrics['phase_seconds']['generation_if']:.2f} s"),
        ("Optimizer minibatch phase wall sum", f"{metrics['phase_seconds']['optimizer_minibatch']:.2f} s"),
        ("CUDA phase peak allocated / reserved", f"{mem['cuda_peak_allocated_gib']:.2f} / "
         f"{mem['cuda_peak_reserved_gib']:.2f} GiB"),
        ("Packed checkpoint bytes / verified reconstructed files", f"{archive['bytes']:,} / "
         f"{metrics['verified_reconstructed_files']}"),
    ):
        lines += [f"| {label} | {value} |"]
    if "runtime_cgroup" in mem:
        cg = mem["runtime_cgroup"]
        lines += [f"| Cgroup lifetime peak / limit, including file cache | {cg['lifetime_peak_gib']:.2f} / "
                  f"{cg['limit_gib']:.2f} GiB |",
                  f"| Highest sampled cgroup anonymous memory | {cg['highest_sampled_anon_gib']:.2f} GiB |",
                  f"| Cgroup max / OOM / OOM-kill counter increases | {cg['event_delta']['max']} / "
                  f"{cg['event_delta']['oom']} / {cg['event_delta']['oom_kill']} |"]
    lines += ["", "These wall and memory numbers describe this cell, not a guarantee of cost or fit for another cell. "
              f"At 9.59 CU/h, that end-to-end window corresponds to approximately "
              f"{motion['end_to_end_seconds']*9.59/3600:.2f} CU of allocation time, not a provider debit "
              "reconciliation and excluding earlier setup or later idle time. The backup window includes controller "
              "and transfer operations, not isolated network time. "
              "The mapped cgroup peak is a lifetime counter and includes page cache, not optimizer-only RAM. "
              "Do not use full-weight timing as a LoRA price or assume LoRA is faster in end-to-end wall time. "
              "Historical local RTX 3090 LoRA timings used different hardware/settings; measure a like-for-like "
              "A100 LoRA batch, including generation and backup, before pricing the remaining grid.",
              "",
              "## Reproducibility and limits",
              "",
              "The [restart check](../stage2-pilot/RESTART-CHECK.md) records matching initial probe values, the same "
              "batch seeds and prompt schedule, and matching logged Step-1 diagnostics. Diagnostics diverged after "
              "the first optimizer update. These observations show non-bitwise reproducibility, not its cause. "
              "This final export additionally establishes token-level agreement below for the overlapping first two "
              "batches without exposing raw IDs or text.",
              "",
              "| Batch | Domain | Exact pilot/restart token sequences | Length or finish mismatches |",
              "| --- | --- | ---: | ---: |"]
    for batch, pair in metrics["restart_raw_comparison"].items():
        for d, row in pair.items():
            lines += [f"| {batch} | {d} | {row['exact_token_sequence_matches']}/{row['n']} | "
                      f"{row['length_or_termination_differences']}/{row['n']} |"]
    lines += ["", "This is one seed and one completed C100 cell. The historical full C100 1e-5 run was trained "
              "on ROCm, so that comparison cannot isolate an LR effect. The planned matched same-backend C000 "
              "at 1e-6 tests balancing at low LR; a later same-backend C100 3e-6 cell would supply a local LR "
              "contrast. These observations cover eight batches, not later or across-seed behavior. Training-prefix counts do not show recovery of downstream content accuracy. "
              "The sealed test remains untouched.", ""]
    lines += ["Training trajectory figure · [SVG](training-trajectory.svg)", ""]
    return "\n".join(lines)


def plot(metrics, target, svg=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    blue, orange = "#1864ab", "#b04b06"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(7.1, 6.9), layout="constrained",
                                  gridspec_kw={"height_ratios": [1, 1, 1.3]})
    batches = metrics["batches"]
    a.plot([r["batch"] for r in batches], [r["if"]["empty_think_first3"] for r in batches],
           "o-", color=blue, linewidth=1.8, markersize=4)
    a.set(ylim=(-.5, 16.5), yticks=[0, 8, 16], ylabel="Count out of 16",
          xticks=list(range(len(batches))), xlabel="Training rollout batch (0-indexed)",
          title="A   IF rollouts starting with the exact empty-think prefix")
    probes = metrics["fixed_probe"]
    measured = [r["if"]["close_geomean_probability"] for r in probes]
    lower = [r["if"]["close_probability_min"] for r in probes]
    upper = [r["if"]["close_probability_max"] for r in probes]
    low, high = min(lower), max(upper)
    gap = max(1e-4, high - low)
    x = list(range(len(probes)))
    b.fill_between(x, lower, upper, color="#9aa3ab", alpha=.25, label="Fixed-prompt min–max")
    b.plot(x, measured, "o-", color=orange, linewidth=1.8, markersize=4, label="Geometric mean")
    b.legend(frameon=False, ncols=2, loc="lower left")
    b.set(ylim=(max(0., low - .15 * gap), min(1., high + .2 * gap)),
          xticks=list(range(len(probes))), xticklabels=["Init", *[str(r["batch"]) for r in probes[1:]]],
          xlabel="Fixed 16-prompt IF probe boundary", ylabel="Geometric mean",
          title="B   Probability of closing think, conditional on a forced prefix")
    b.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
    steps = [r["optimizer_step"] for r in metrics["optimizer"]]
    c.axhspan(.15, .25, color="#9aa3ab", alpha=.20, label="Predicted Step-2 band")
    c.axvline(2, color="#808487", linestyle=":", linewidth=1.2)
    for domain, color in zip(DOMAINS, (blue, orange), strict=True):
        c.plot(steps, [r[domain]["mean_clip_fraction"] for r in metrics["optimizer"]], color=color,
               label=domain.upper(), linewidth=1.8)
    c.set(xlabel="Optimizer step", ylabel="Mean clip fraction",
          title="C   Clipping over all optimizer steps; prediction is for Step 2 only",
          ylim=(0., max(.3, 1.1 * max(r[d]["mean_clip_fraction"]
                                                        for d in DOMAINS for r in metrics["optimizer"]))))
    c.legend(frameon=False, ncols=3, loc="upper left")
    for axis in (a, b, c):
        axis.grid(axis="y", color="#d0d4d7", alpha=.55, linewidth=.6)
    fig.savefig(target, dpi=155, metadata={"Title": "Full C100 seed 29 training diagnostics"})
    if svg is not None:
        with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "ee599-h1-c100"}):
            fig.savefig(svg, metadata={"Title": "Full C100 seed 29 training diagnostics", "Date": None})
    plt.close(fig)


def full_readout():
    train, train_receipt, pack_receipt, download, archive, end, runtime, schedule, sources = verify_full_backup()
    raw, metrics = summarize(train, 8)
    restart, pilot_source = compare_restart(raw, ROOT / "host-logs/controller")
    pack_start = pack_receipt["updated_at"] - pack_receipt["elapsed_seconds"]
    metrics.update({"run_id": RUN, "status": "complete_verified_backup",
                    "runtime": runtime, "training_schedule": schedule,
                    "archive": archive,
                    "verified_reconstructed_files": download["verified_reconstruction_files_in_pack_receipt"],
                    "backup_verified_utc": datetime.fromtimestamp(download["checked_at_unix"], timezone.utc).isoformat(),
                    "restart_raw_comparison": restart,
                    "timing": {"train_wrapper_seconds": train_receipt["elapsed_seconds"],
                               "pack_wrapper_seconds": pack_receipt["elapsed_seconds"],
                               "handoff_seconds": pack_start - train_receipt["updated_at"],
                               "backup_window_seconds": download["checked_at_unix"] - pack_receipt["updated_at"],
                               "end_to_end_seconds": download["checked_at_unix"] - train_receipt["updated_at"]
                               + train_receipt["elapsed_seconds"]}})
    sources.append(pilot_source)
    readme = OUT / "README.md"
    summary = OUT / "summary.json"
    files = OUT / "evidence-sha256.json"
    figure = OUT / "training-trajectory.png"
    svg = OUT / "training-trajectory.svg"
    need(not any(p.exists() for p in (readme, summary, files, figure, svg)), "Refusing to overwrite a published readout")
    result = markdown(metrics)
    plot(metrics, figure, svg)
    summary.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    readme.write_text(result)
    inventory = {path.relative_to(ROOT).as_posix(): identity(path)
                 for path in sorted(set(sources + [readme, summary, figure, svg]))}
    files.write_text(json.dumps({"schema_version": 1, "path_root": ROOT.name + "/", "run_id": RUN,
                                 "files": inventory}, indent=2) + "\n")
    print(f"Wrote {len(inventory)} verified evidence identities and the Stage 2 C100 readout.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-pilot-schema", action="store_true", help="CPU-only dry run, creates no final artifacts")
    args = parser.parse_args()
    if args.check_pilot_schema:
        _, metrics = summarize(ROOT / "host-logs/controller/train-pilot-full-c100-lr1e6/metadata", 2)
        print(json.dumps({k: metrics[k] for k in ("rollout_totals", "trainer_seconds", "memory")}, indent=2))
        return
    full_readout()


if __name__ == "__main__":
    main()
