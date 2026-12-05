"""Verify a completed mechanistic trainer boundary and pin its evaluation files.

Run on the runtime that retained checkpoints, or restore one weights-only
checkpoint at a time into scratch; no permanent uncompressed copy is needed.
The run directory needs status.json, resolved_config.json, training.jsonl,
rollouts.jsonl, fixed_probe_manifest.json (if configured), and the terminal
checkpoint under checkpoints/final or checkpoints/batch-NNNNN. For a local
restore, place downloaded metadata alongside the reconstructed checkpoint.

Use final-eval-archive.json from the trusted pack_run/export step and its
independently recorded digest. This binds the exact exported safetensor bytes
and terminal receipt; it does not claim to recreate the trainer's PyTorch
parameter-name digest from safetensors. Do not calculate a new expected SHA
from the same untrusted backup being validated. A validated resource pilot
remains a pilot; only the frozen scientific budget is eligible for reporting.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
import re

if __package__:
    from .evaluate_domains import artifact_identity, file_hash, object_hash
    from .train import resolve_config
else:
    from evaluate_domains import artifact_identity, file_hash, object_hash
    from train import resolve_config

SHA = re.compile(r"[0-9a-f]{64}")
MODEL_WEIGHT = re.compile(r"model(?:-(\d+)-of-(\d+))?\.safetensors")
ADAPTER_WEIGHT = re.compile(r"adapter_model(?:-(\d+)-of-(\d+))?\.safetensors")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def reject_constant(value):
    raise ValueError(f"Invalid JSON number: {value}")


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(text):
    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_keys)


def read_json(path):
    return parse_json(path.read_text(encoding="utf-8"))


def regular(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or nonregular file: {path}")
    return path


def named_weights(files, kind):
    """Validate receipt inventories without importing a model or reading its tensors."""
    regex = MODEL_WEIGHT if kind == "full" else ADAPTER_WEIGHT
    matched = {name: regex.fullmatch(name) for name in files if name.endswith((".safetensors", ".bin"))}
    require(matched and all(matched.values()), "Missing or unexpected safetensor weight files")
    require(all(files[name]["bytes"] > 0 for name in matched), "Empty safetensor weight file")
    parts = [match.groups() for match in matched.values()]
    if any(part == (None, None) for part in parts):
        require(parts == [(None, None)], "Mixed sharded and unsharded weights")
    else:
        totals = {int(total) for _, total in parts}
        require(totals == {len(parts)} and {int(index) for index, _ in parts} == set(range(1, len(parts) + 1)),
                "Incomplete or inconsistent weight shards")
    return set(matched)


def check_inventory(files, kind):
    require(isinstance(files, dict) and bool(files), "Missing artifact inventory")
    require(all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                and isinstance(entry, dict) and set(entry) == {"bytes", "sha256"}
                and type(entry["bytes"]) is int and entry["bytes"] > 0 and is_sha(entry["sha256"])
                for name, entry in files.items()), "Malformed artifact inventory")
    config = "config.json" if kind == "full" else "adapter_config.json"
    require(config in files, f"Missing {config}")
    weights = named_weights(files, kind)
    if any("-of-" in name for name in weights):
        prefix = "model" if kind == "full" else "adapter_model"
        require(f"{prefix}.safetensors.index.json" in files, "Missing index for sharded weights")
    return weights


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [parse_json(line) for line in stream if line.strip()]


def verify_archive_proof(run, checkpoint, receipt, kind, digest, archive_receipt, archive_sha):
    from safetensors import safe_open

    require(is_sha(archive_sha) and file_hash(regular(archive_receipt)) == archive_sha,
            "Independently pinned source archive receipt hash mismatch")
    proof = read_json(archive_receipt)
    require(proof["format"] == 1 and proof["run_id"] == receipt["run_id"]
            and proof["parameterization"] == kind
            and proof["checkpoint_relative_path"] == checkpoint.relative_to(run).as_posix(),
            "Source archive receipt names a different checkpoint")
    require(proof["checkpoint_identity"] == {key: receipt[key] for key in
            ("checkpoint_format", "optimizer_steps", "completed_rollout_batches", digest)},
            "Source archive parameter identity or boundary mismatch")
    require(proof["run_metadata_sha256"] == {key: file_hash(run / key) for key in
            ("status.json", "resolved_config.json")}, "Source archive run metadata mismatch")
    required = proof["reconstructed_files"]
    require(set(required) == {p.name for p in checkpoint.iterdir() if p.name != "training_state.pt"},
            "Restored checkpoint inventory differs from source archive")
    for name, expected in required.items():
        require(Path(name).name == name, "Invalid source receipt filename")
        path = regular(checkpoint / name)
        require(expected == {"bytes": path.stat().st_size, "sha256": file_hash(path)},
                f"Restored checkpoint does not match source archive: {name}")
        if name.endswith(".safetensors"):
            with safe_open(path, framework="np") as tensor_file:
                require(bool(tensor_file.keys()), f"No tensors in {name}")
    return proof


def runtime_identity(status, config):
    hardware, versions = status["hardware"], status["versions"]
    require(isinstance(hardware["gpu"], str) and hardware["gpu"] and hardware["memory_gib"] > 0
            and all(versions.get(key) for key in ("torch", "transformers", "peft", "accelerate"))
            and bool(versions.get("cuda")) != bool(versions.get("hip"))
            and status["attention_backend"] == config["attention_backend"]
            and status["optimizer_placement"] == config["optimizer_placement"],
            "Incomplete or off-plan training runtime")
    if config.get("allocator_environment") is not None:
        require(status["allocator_environment"] == config["allocator_environment"], "Off-plan allocator environment")
    return {"hardware": hardware, "versions": versions, "attention_backend": status["attention_backend"],
            "allocator_backend": status["allocator_backend"], "allocator_environment": status["allocator_environment"]}


def check_training(run, config, training_data, mapping, events, status):
    from src.trainer import PromptSchedule, expand_rollout_rows

    batches, settings = config["max_rollout_batches"], config["training"]
    group = config["extensions"]["rollouts_per_prompt"]
    require(group == 1, "Mechanistic grid validation supports only independent trajectories")
    planned = []
    schedule = PromptSchedule(training_data, config["seed"])
    for batch in range(batches):
        rows = expand_rollout_rows(schedule.next_batch(settings["rollout_batch_size"]), group, batch)
        planned.extend((batch, row["domain"], str(row["id"]), row["_group_id"], row["_rollout_id"], row["prompt"])
                       for domain in ("math", "if") for row in rows if row["domain"] == domain)
    rollouts = read_rows(run / "rollouts.jsonl")
    logged = [event for event in events if event["event"] == "rollout"]
    fields = ("batch", "domain", "id", "group_id", "rollout_id", "teacher",
              "prompt_tokens", "response_tokens", "termination")
    key = lambda r: (r["batch"], r["domain"], str(r["id"]), r["group_id"], r["rollout_id"])
    require([(*key(row), row["prompt"]) for row in rollouts] == planned
            and [tuple(row[field] for field in fields) for row in rollouts] ==
                [tuple(row[field] for field in fields) for row in logged], "Off-plan or missing rollout schedule")
    require(all(row["teacher"] == mapping[row["domain"]] and row["response_tokens"] > 0
                and row["prompt_tokens"] > 0 and len(row["generated_token_ids"]) == row["response_tokens"]
                for row in rollouts), "Teacher routing or rollout token counts disagree")
    # Match every scoring event inside its actual batch, not an aggregate
    # domain/token histogram that could conceal wrong-batch substitutions.
    by_batch = {}
    current = None
    for event in events:
        if event["event"] == "rollout_batch_start":
            batch = event["batch"]
            require(current is None and batch == len(by_batch) and batch < batches
                    and event["rollout_seed"] == config["seed"] + 1000003 * (batch + 1)
                    and event["rollouts_per_prompt"] == group
                    and event["trajectory_batch_size"] == settings["rollout_batch_size"],
                    "Wrong batch seed or rollout geometry")
            current = batch
            by_batch[batch] = []
        if event["event"] == "phase" and event["phase"] == "teacher_candidate_scores":
            require(current is not None and event["success"] is True, "Teacher scored outside a completed batch")
            by_batch[current].append((event["teacher"], event["domain"], event["tokens"], event["context_tokens"]))
        if event["event"] == "rollout_batch_complete":
            batch = event["batch"]
            actual = [row for row in rollouts if row["batch"] == batch]
            wanted = [(name, row["domain"], row["response_tokens"], row["prompt_tokens"] + row["response_tokens"])
                      for name in sorted(set(mapping.values())) for row in actual if row["teacher"] == name]
            require(current == batch and by_batch[batch] == wanted
                    and event["optimizer_steps"] == (batch + 1) * config["optimizer_updates_per_rollout"]
                    and event["generated_tokens"] == sum(row["response_tokens"] for row in actual)
                    and event["termination_counts"] == dict(Counter(row["termination"] for row in actual)),
                    "Teacher scoring or training completion disagrees with the planned batch")
            current = None
    require(current is None and len(by_batch) == batches, "Missing training batch receipts")
    optimizer = [e for e in events if e["event"] == "optimizer_step"]
    row_map = {row["rollout_id"]: row for row in rollouts}
    seen = Counter()
    for step in optimizer:
        samples = step["samples"]
        require(type(step["gradient_clipped"]) is bool and step["learning_rate"] == settings["lr"]
                and len(samples) == settings["minibatch_size"]
                and all(type(v) in (int, float) and math.isfinite(v)
                        for v in (step["loss"], step["gradient_norm"], *(item["loss"] for item in samples))),
                "Incomplete or invalid optimizer diagnostics")
        require(len({item["rollout_id"] for item in samples}) == len(samples)
                and Counter(item["domain"] for item in samples) ==
                    dict.fromkeys(("math", "if"), settings["minibatch_size"] // 2),
                "Optimizer minibatch is not paired by domain")
        token_n = 0
        for sample in samples:
            origin = row_map[sample["rollout_id"]]
            require(origin["batch"] == step["batch"] and all(origin[field] == sample[field]
                    for field in ("id", "group_id", "domain")), "Optimizer sample does not match its rollout")
            seen[sample["rollout_id"]] += 1
            token_n += origin["response_tokens"]
        require(step["valid_tokens"] == token_n, "Optimizer token accounting mismatch")
    require(seen == dict.fromkeys(row_map, settings["ppo_epochs"]), "Incomplete optimizer trajectory coverage")
    tokens = sum(row["response_tokens"] for row in rollouts)
    require(status["generated_tokens"] == status["teacher_scored_tokens"] == tokens
            and status["optimizer_tokens"] == sum(step["valid_tokens"] for step in optimizer),
            "Run status token totals do not match routed rollouts and optimizer logs")
    return {"trajectories_per_batch": settings["rollout_batch_size"], "ordered_trajectories": len(planned),
            "ordered_schedule_sha256": object_hash([row[:5] for row in planned])}


def check_probe(run, config, training_data, events, mapping, probe_data, probe_sha):
    from src.fixed_probe import CONTROLS, KL_DEFINITION, PREFIX, select_rows

    fixed = config.get("fixed_probe")
    if fixed is None:
        return None
    require(probe_data is not None and is_sha(probe_sha) and file_hash(regular(probe_data)) == probe_sha,
            "Fixed probe requires independently pinned development inputs")
    manifest = read_json(regular(run / "fixed_probe_manifest.json"))
    planned = select_rows(probe_data, read_rows(training_data), fixed["seed"])
    keys = lambda rows: [(str(r["id"]), r["domain"]) for r in rows]
    require(manifest["dev_sha256"] == probe_sha and manifest["sampling_seed"] == fixed["seed"]
            and manifest["prefix_token_ids"] == list(PREFIX) and manifest["control_token_ids"] == CONTROLS
            and manifest["kl_definition"] == KL_DEFINITION and manifest["teacher_mapping"] == mapping
            and keys(manifest["rows"]) == keys(planned)
            and all(is_sha(r["input_ids_sha256"]) and r["input_tokens"] > 0 for r in manifest["rows"]),
            "Fixed-probe manifest differs from frozen selection")
    probes = [row for row in events if row["event"] == "fixed_position2_probe"]
    require([row["batch"] for row in probes] == list(range(-1, config["max_rollout_batches"])),
            "Incomplete or duplicate fixed probes")
    metrics = ("teacher_top16_kl_nats", "teacher_top16_plus_tail_kl_nats", "log_p_think_close",
               "log_p_okay", "log_p_im_end", "teacher_top16_mass", "student_mass_on_teacher_top16")
    for row in probes:
        require(keys(row["rows"]) == keys(planned) and set(row["domains"]) == set(mapping)
                and all(r["teacher"] == mapping[r["domain"]] for r in row["rows"])
                and all(row["domains"][d]["n"] == 16 and row["domains"][d]["teacher"] == mapping[d] for d in mapping),
                "Fixed probes do not cover the same questions and teacher routes")
        for domain, aggregate in row["domains"].items():
            selected = [stats for stats in row["rows"] if stats["domain"] == domain]
            require(all(math.isclose(aggregate[key], sum(stats[key] for stats in selected) / len(selected),
                                     rel_tol=1e-12, abs_tol=1e-12) for key in metrics),
                    "Fixed-probe domain means do not match per-question values")
        for stats in (*row["rows"], *row["domains"].values()):
            require(all(type(stats[k]) in (int, float) and math.isfinite(stats[k]) for k in metrics),
                    "Missing or nonfinite fixed-probe metrics")
    return {"dev_sha256": probe_sha, "questions": len(planned), "boundaries": len(probes),
            "manifest_sha256": file_hash(run / "fixed_probe_manifest.json")}


def validate_run(run, config_path, config_sha, train_sha, training_data, archive_receipt, archive_sha,
                 probe_data=None, probe_sha=None):
    """Validate frozen config, run status, counts, receipt, and bytes on a portable restore."""
    paths = {name: regular(run / name) for name in ("resolved_config.json", "status.json", "training.jsonl")}
    require(is_sha(config_sha) and file_hash(regular(config_path)) == config_sha, "Frozen config hash mismatch")
    require(is_sha(train_sha) and file_hash(regular(training_data)) == train_sha, "Frozen training data hash mismatch")
    config, status = resolve_config(read_json(config_path)), read_json(paths["status.json"])
    require(read_json(paths["resolved_config.json"]) == config, "Resolved config differs from frozen config")
    kind = config["parameterization"]
    digest_key = "student_sha256" if kind == "full" else "adapter_sha256"
    batches = config["max_rollout_batches"]
    updates = config["optimizer_updates_per_rollout"]
    target = {"run_id": config["run_id"], "completed_rollout_batches": batches,
              "optimizer_steps": batches * updates, "partial_batch": None}
    require(status["status"] == "complete" and status["parameterization"] == kind
            and status["train_file_sha256"] == train_sha
            and all(status[key] == val for key, val in target.items()), "Incomplete or off-plan training status")
    teacher = {"A": "math_teacher", "B": "if_teacher", "C": None}[config["arm"]]
    mapping = {domain: teacher or f"{domain}_teacher" for domain in ("math", "if")}
    require(status["teacher_by_prompt_domain"] == mapping, "Off-plan teacher map")
    runtime = runtime_identity(status, config)
    scope = (2_812_430_336 if config["freeze_embeddings"] else 3_075_098_624) if kind == "full" else 30_228_480
    require(status["trainable_parameters"] == scope and
            (kind != "lora" or config["training"]["lora_rank"] == 16), "Off-plan trainable parameter scope")
    require(kind != "full" or status["optimizer"] ==
            "AdamW with FP32 master weights and moments, BF16 working weights and gradients",
            "Full training did not record FP32 master optimizer")
    checkpoint_path = Path(status["latest_checkpoint"])
    label = checkpoint_path.name
    expected = Path(config["output_dir"]) / "checkpoints" / label
    require(label in {"final", f"batch-{batches:05d}"} and
            (checkpoint_path == expected or
             (not expected.is_absolute() and checkpoint_path.parts[-len(expected.parts):] == expected.parts)),
            "Status does not name this run's terminal checkpoint")
    checkpoint = run / "checkpoints" / label
    require(checkpoint.is_dir() and not checkpoint.is_symlink() and not checkpoint.parent.is_symlink(),
            "Missing real terminal checkpoint directory")
    receipt_path = regular(checkpoint / "checkpoint_receipt.json")
    receipt = read_json(receipt_path)
    require(all(receipt[key] == val for key, val in target.items()), "Checkpoint receipt is off-plan")
    other = "adapter_sha256" if kind == "full" else "student_sha256"
    initial, final = status[f"initial_{digest_key}"], status[f"final_{digest_key}"]
    require(other not in receipt and is_sha(initial) and is_sha(final) and receipt[digest_key] == final
            and status[digest_key.removesuffix("_sha256") + "_changed"] is (initial != final),
            "Checkpoint and status parameter identities disagree")
    entries = list(checkpoint.iterdir())
    require(all(path.is_file() and not path.is_symlink() for path in entries),
            "Nonregular file in checkpoint")
    proof = verify_archive_proof(run, checkpoint, receipt, kind, digest_key, archive_receipt, archive_sha)
    require(proof["base"]["revision"] == config["model_revisions"]["student"], "Unpinned student base revision")
    identity = artifact_identity(checkpoint, adapter=kind == "lora")
    weights = check_inventory(identity["files"], kind)
    require({path.name for path in entries if path.suffix in {".bin", ".safetensors"}} == weights,
            "Unexpected weight files in checkpoint")
    require(status["freeze_embeddings"] is config["freeze_embeddings"],
            "Recorded embedding scope deviates from freeze")
    for index in (name for name in identity["files"] if name.endswith(".index.json")):
        weight_map = read_json(checkpoint / index)["weight_map"]
        require(isinstance(weight_map, dict) and set(weight_map.values()) == weights,
                "Checkpoint index does not cover exactly the hashed shards")
    events = read_rows(paths["training.jsonl"])
    require(all(row.get("run_id") == config["run_id"] for row in events),
            "Training log contains events belonging to a different run")
    completions = [row["batch"] for row in events if row["event"] == "rollout_batch_complete"]
    steps = [(row["optimizer_step"], row["batch"], row["step_in_batch"])
             for row in events if row["event"] == "optimizer_step"]
    object_hash(events)  # Reject nonfinite logs and nested sample diagnostics.
    require(completions == list(range(batches)), "Missing or duplicate rollout completions")
    require(steps == [(i + 1, i // updates, i % updates + 1) for i in range(batches * updates)],
            "Missing or off-plan optimizer steps")
    schedule = check_training(run, config, training_data, mapping, events, status)
    probe = check_probe(run, config, training_data, events, mapping, probe_data, probe_sha)
    paths["rollouts.jsonl"] = run / "rollouts.jsonl"
    return {"schema_version": 2, "status": "complete", **target,
            "parameterization": kind, "seed": config["seed"], "arm": config["arm"],
            "teacher_by_prompt_domain": mapping, "training_data_sha256": train_sha,
            "frozen_config_sha256": config_sha, "initial_parameter_sha256": initial,
            "parameter_identity": {digest_key: final}, "checkpoint_label": label,
            "checkpoint_receipt_sha256": file_hash(receipt_path),
            "checkpoint_files": identity["files"], "archive_receipt_sha256": archive_sha,
            "base_identity": proof["base"], "runtime": runtime, "schedule": schedule, "probe": probe,
            "trainable_parameters": scope, "optimizer_placement": status["optimizer_placement"],
            "run_file_sha256": {name: file_hash(path) for name, path in paths.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("run", "config", "training-data", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--archive-receipt", type=Path, required=True,
                        help="Source-side final-eval-archive.json from verified pack_run")
    parser.add_argument("--archive-receipt-sha256", required=True, help="Independently recorded digest, not a new local hash")
    parser.add_argument("--probe-data", type=Path)
    parser.add_argument("--probe-data-sha256")
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--training-data-sha256", required=True)
    args = parser.parse_args()
    result = validate_run(args.run, args.config, args.config_sha256, args.training_data_sha256, args.training_data,
                          args.archive_receipt, args.archive_receipt_sha256, args.probe_data, args.probe_data_sha256)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
