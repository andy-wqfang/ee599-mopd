"""Build a paired mechanistic dev/final report from completed evaluator artifacts.

This tool never loads models or launches inference. The final path requires an
externally frozen spec hash and is intended only after authorized evaluation.

Spec paths are relative to the spec file, unless given as absolute paths.
Required top-level fields are stage ("dev" or "final"), data, data_sha256,
and candidates (an object keyed by reporting name). Candidate fields are:

  baseline  kind, evaluation, model_files (pinned evaluator file inventory)
  full      kind, evaluation, run_id, validation, validation_sha256, frozen_config_sha256
  lora      full candidate fields plus the pinned model_files of its base

A validation path points to the receipt from scripts/validate_run.py.
Pin model_files from an independently verified local checkpoint's
artifact_identity(path)["files"], not from an unverified evaluation manifest.
Every evaluation directory needs manifest.json, runtime.json, summary.json
and responses.jsonl. Use the same pinned tokenizer and evaluation protocol
for every model, with one math sample on dev. Optional bootstrap_draws and
bootstrap_seed default to 2000 and 1701. Reports never overwrite a prior file.

For final, freeze protocol_sha256 and runtime_sha256 in the spec with the
finalist identities before inference, and supply the externally recorded spec
hash explicitly. This is a report check, not authorization to unseal. The
full test cost is unknown until measured; no test run is scheduled here.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import random
import math

if __package__:
    from . import vllm_stage3_contract as local_vllm
    from .evaluate_domains import file_hash, object_hash, make_tasks, planned_batches
    from .validate_run import check_inventory, is_sha, parse_json, read_json, require
else:
    import vllm_stage3_contract as local_vllm
    from evaluate_domains import file_hash, object_hash, make_tasks, planned_batches
    from validate_run import check_inventory, is_sha, parse_json, read_json, require

from src.verifiers import constraint_spec, evaluator_name

DOMAINS = ("math", "if")
FINAL_SPLITS = {("math", "aime24"): 30, ("math", "aime25"): 30,
                ("if", "eval_ifeval_aligned"): 541, ("if", "eval_ifbench_test_aligned"): 300}
FINAL_DECODER = {"seed": 1701, "math_max_new_tokens": 8192, "if_max_new_tokens": 1024,
                 "math_temperature": .6, "if_temperature": 1.0, "top_p": .95, "top_k": 20}
OPEN_THINK = re.compile(r"</?think>", re.IGNORECASE)


def benchmark(row):
    return str(row.get("dataset") or row.get("data_source") or row.get("evaluator") or row["domain"])


def read_inputs(path, expect_sha, stage):
    require(is_sha(expect_sha) and file_hash(path) == expect_sha, "Frozen evaluation inputs changed")
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = parse_json(line)
        require(type(row["id"]) in (str, int) and str(row["id"]) and row["domain"] in DOMAINS,
                "Malformed evaluation ID or domain")
        key = str(row["id"])
        require(key not in rows, "Duplicate evaluation ID")
        prompt = row["prompt"]
        require(isinstance(prompt, list) and prompt and all(isinstance(msg, dict)
                and isinstance(msg.get("role"), str) and isinstance(msg.get("content"), str)
                for msg in prompt), "Malformed evaluation prompt")
        rows[key] = row
    if stage == "dev":
        require(Counter(row["domain"] for row in rows.values()) == {"math": 128, "if": 128},
                "Development input must contain 128 math and 128 IF questions")
    else:
        require(Counter((r["domain"], benchmark(r)) for r in rows.values()) == FINAL_SPLITS,
                "Final input does not match frozen benchmark denominators")
    return rows


def read_candidate_artifacts(expected, observed, root, strict_base=False):
    """Pin candidate identity using files, never path names on an ephemeral VM."""
    kind = expected["kind"]
    require(kind in {"baseline", "full", "lora"}, "Unsupported candidate kind")
    if kind == "baseline":
        require(observed["adapter"] is None, "Baseline is not adapter-free")
        check_inventory(expected["model_files"], "full")
        require(observed["model"]["files"] == expected["model_files"], "Baseline weights do not match freeze")
        return {"kind": kind, "model_files": expected["model_files"]}

    path = root / expected["validation"]
    require(is_sha(expected["validation_sha256"]) and file_hash(path) == expected["validation_sha256"],
            "Training validation receipt hash mismatch")
    receipt = read_json(path)
    digest_key = "student_sha256" if kind == "full" else "adapter_sha256"
    identity = receipt["parameter_identity"]
    require(receipt["schema_version"] == 2 and receipt["status"] == "complete" and receipt["parameterization"] == kind
            and receipt["run_id"] == expected["run_id"]
            and is_sha(expected["frozen_config_sha256"])
            and receipt["frozen_config_sha256"] == expected["frozen_config_sha256"] and set(identity) == {digest_key}
            and is_sha(identity[digest_key]), "Validation is not for the frozen candidate")
    require(receipt["completed_rollout_batches"] == 8 and receipt["optimizer_steps"] == 32
            and receipt["partial_batch"] is None
            and receipt["schedule"]["trajectories_per_batch"] == 32 and receipt["schedule"]["ordered_trajectories"] == 256
            and receipt["seed"] == 29 and receipt["probe"]["questions"] == 32 and receipt["probe"]["boundaries"] == 9
            and is_sha(receipt["archive_receipt_sha256"]), "Candidate does not have the frozen eight-batch scientific budget")
    files = receipt["checkpoint_files"]
    check_inventory(files, kind)
    if kind == "full":
        require(observed["adapter"] is None and observed["model"]["files"] == files,
                "Evaluation did not load validated full-weight files")
    else:
        check_inventory(expected["model_files"], "full")
        require(observed["model"]["files"] == expected["model_files"] and observed["adapter"] is not None
                and observed["adapter"]["files"] == files, "Evaluation did not load the validated LoRA and pinned base")
    if kind == "lora":
        if strict_base:
            base_files = receipt["base_identity"]["files"]
            evaluation_files = {k: v for k, v in base_files.items() if k in ("config.json", "generation_config.json",
                                "special_tokens_map.json") or k.startswith(("tokenizer", "chat_template", "model", "pytorch_model"))}
            require(evaluation_files == expected["model_files"], "LoRA base config/tokenizer or weights differ from the archive base")
        packed_base_weights = {name: item for name, item in receipt["base_identity"]["files"].items()
                               if name.endswith(".safetensors")}
        evaluated_base_weights = {name: item for name, item in expected["model_files"].items()
                                  if name.endswith(".safetensors")}
        require(packed_base_weights == evaluated_base_weights, "LoRA base differs from source archive base")
    training_identity = {k: receipt[k] for k in ("schedule", "runtime", "training_data_sha256", "base_identity", "probe")}
    training_identity["probe"] = {k: receipt["probe"][k] for k in ("dev_sha256", "questions", "boundaries")}
    return {"kind": kind, "run_id": receipt["run_id"], "parameter_identity": identity,
            "validation_sha256": expected["validation_sha256"], "training_identity": training_identity}


def vllm_dev_candidate_sha(expected):
    """Bind a dev result to science identity, not a mutable report roster/path."""
    kind = expected["kind"]
    fields = (("kind", "model_files") if kind == "baseline" else
              ("kind", "run_id", "validation_sha256", "frozen_config_sha256", "model_files") if kind == "lora" else
              ("kind", "run_id", "validation_sha256", "frozen_config_sha256"))
    return object_hash({key: expected[key] for key in fields})


def validate_vllm_final_roster(spec, root):
    """Validate all finalist/archive metadata before accessing any scored input."""
    required = {"stage", "engine_profile", "data", "data_sha256", "protocol_sha256", "runtime_sha256", "candidates"}
    require(isinstance(spec, dict) and required <= set(spec) <= required | {"bootstrap_draws", "bootstrap_seed"}
            and spec["stage"] == "final" and spec["engine_profile"] in local_vllm.PROFILES
            and all(is_sha(spec[key]) for key in ("data_sha256", "protocol_sha256", "runtime_sha256"))
            and isinstance(spec["data"], str) and spec["data"]
            and type(spec.get("bootstrap_draws", 2000)) is int and spec.get("bootstrap_draws", 2000) > 0
            and type(spec.get("bootstrap_seed", 1701)) is int and spec.get("bootstrap_seed", 1701) >= 0
            and isinstance(spec["candidates"], dict) and len(spec["candidates"]) >= 2,
            "Invalid frozen vLLM final roster schema")
    data_path = (root / spec["data"]).resolve()
    destinations, training, run_ids = set(), [], set()
    for name, expected in spec["candidates"].items():
        require(isinstance(name, str) and name.strip() and isinstance(expected, dict)
                and isinstance(expected.get("evaluation"), str) and expected["evaluation"], "Invalid frozen finalist name/path")
        destination = (root / expected["evaluation"]).resolve()
        require(destination not in destinations and destination != data_path
                and destination not in data_path.parents, "Duplicate or unsafe finalist output path")
        destinations.add(destination)
        kind = expected.get("kind")
        base = {"kind", "evaluation"}
        trained = {"run_id", "validation", "validation_sha256", "frozen_config_sha256", "archive_receipt", "archive_receipt_sha256"}
        if kind == "baseline":
            require(set(expected) == base | {"model_files"}, "Invalid baseline finalist schema")
            check_inventory(expected["model_files"], "full")
            continue
        require(kind in {"full", "lora"} and set(expected) == base | trained | ({"model_files"} if kind == "lora" else set()),
                "Invalid trained finalist schema")
        require(isinstance(expected["run_id"], str) and expected["run_id"] and expected["run_id"] not in run_ids
                and all(isinstance(expected[k], str) and expected[k] for k in ("validation", "archive_receipt"))
                and all(is_sha(expected[k]) for k in ("validation_sha256", "frozen_config_sha256", "archive_receipt_sha256")),
                "Invalid finalist validation/pack pins or duplicate training run")
        run_ids.add(expected["run_id"])
        validation, archive = ((root / expected[k]).resolve() for k in ("validation", "archive_receipt"))
        require(validation != archive and data_path not in {validation, archive}
                and file_hash(validation) == expected["validation_sha256"]
                and file_hash(archive) == expected["archive_receipt_sha256"], "Frozen finalist validation or archive receipt changed")
        receipt, proof = read_json(validation), read_json(archive)
        files = receipt["checkpoint_files"]
        observed = {"model": {"files": files if kind == "full" else expected["model_files"]},
                    "adapter": {"files": files} if kind == "lora" else None}
        training.append(read_candidate_artifacts(expected, observed, root, strict_base=True)["training_identity"])
        digest_key = "student_sha256" if kind == "full" else "adapter_sha256"
        stored = proof["archive"]
        require(receipt["archive_receipt_sha256"] == expected["archive_receipt_sha256"]
                and proof["format"] == 1 and proof["run_id"] == expected["run_id"] and proof["parameterization"] == kind
                and proof["purpose"] == "weights-only evaluation backup"
                and proof["exact_resume_supported"] is False and proof["base"] == receipt["base_identity"]
                and receipt["checkpoint_label"] in {"final", "batch-00008"}
                and proof["checkpoint_relative_path"] == f'checkpoints/{receipt["checkpoint_label"]}'
                and proof["checkpoint_identity"]["completed_rollout_batches"] == 8
                and proof["checkpoint_identity"]["optimizer_steps"] == 32
                and proof["checkpoint_identity"][digest_key] == receipt["parameter_identity"][digest_key]
                and proof["run_metadata_sha256"] == {k: receipt["run_file_sha256"][k] for k in ("status.json", "resolved_config.json")}
                and all(proof["reconstructed_files"].get(k) == v for k, v in files.items())
                and proof["reconstructed_files"]["checkpoint_receipt.json"]["sha256"] == receipt["checkpoint_receipt_sha256"]
                and isinstance(stored["name"], str) and Path(stored["name"]).name == stored["name"]
                and type(stored["bytes"]) is int and stored["bytes"] > 0 and is_sha(stored["sha256"])
                and proof["codec"] == ("MOPD-checkpoint-delta-v1+gzip" if kind == "full" else "tar+gzip"),
                "Frozen finalist archive identity differs from validated checkpoint")
    require(not training or all(t == training[0] for t in training), "Frozen roster mixes training schedules, sources, or backends")


def runtime_key(runtime):
    required = ("gpu", "cuda", "hip", "versions", "allowed_sdpa_backends",
                "resolved_stop_token_ids", "pad_token_id", "chat_template_sha256", "tokenizer_vocab_sha256")
    key = {field: runtime[field] for field in required}
    require(isinstance(key["gpu"], str) and key["gpu"] and (key["cuda"] or key["hip"])
            and all(key["versions"].get(name) for name in ("torch", "transformers", "peft"))
            and key["resolved_stop_token_ids"]
            and all(is_sha(key[field]) for field in ("chat_template_sha256", "tokenizer_vocab_sha256")),
            "Incomplete evaluator runtime identity")
    return key


def validate_vllm_analysis_sources(protocol):
    require(protocol["sources"]["reporter"] == file_hash(__file__)
            and protocol["sources"]["training_validator"] == file_hash(local_vllm.VALIDATOR_SOURCE),
            "Executed vLLM report or training validator differs from frozen analysis code")


def unclosed_think(text):
    depth = 0
    for match in OPEN_THINK.finditer(text):
        if match.group(0).startswith("</"):
            depth = max(0, depth - 1)
        else:
            depth += 1
    return depth > 0


def score_item(item, source, eos_ids):
    domain = source["domain"]
    verification = item["verification"]
    require(verification.get("evaluator") == evaluator_name(source), "Response grader differs from frozen source")
    verdict = verification["status"]
    require(verdict in {"pass", "fail"} and type(verification["score"]) in (int, float)
            and verification["score"] == int(verdict == "pass"), "Unscored or inconsistent result")
    require(item["finish_reason"] in {"eos", "token_cap", "other_stop"}, "Invalid completed finish reason")
    tokens = item["generated_tokens"]
    require(type(tokens) is int and 0 <= tokens <= item["max_new_tokens"]
            and len(item["generated_token_ids"]) == tokens, "Invalid generation token counts")
    eos_positions = [i for i, token in enumerate(item["generated_token_ids"]) if token in eos_ids]
    require((item["finish_reason"] == "eos" and eos_positions == [tokens - 1])
            or (item["finish_reason"] == "token_cap" and not eos_positions and tokens == item["max_new_tokens"])
            or (item["finish_reason"] == "other_stop" and not eos_positions and tokens < item["max_new_tokens"]),
            "Finish reason conflicts with generated tokens")
    expected = item["checker_response"].lstrip().startswith("<think>\n</think>")
    details = verification.get("details") or {}
    checks = verification.get("constraint_results") or []
    if domain == "if":
        require(isinstance(checks, list) and len(checks) == len(constraint_spec(source)[0])
                and all(type(check) is bool for check in checks)
                and details.get("content_ok") is all(checks)
                and details.get("think_format_ok") is expected, "Incomplete or inconsistent IF diagnostics")
        evaluator = verification.get("evaluator")
        if evaluator == "nemotron_if":
            require((verdict == "pass") == (all(checks) and expected), "Inconsistent Nemotron strict score")
        elif evaluator in {"ifeval", "ifbench"}:
            require((verdict == "pass") == all(checks), "Inconsistent benchmark strict score")
        else:
            raise ValueError("Unexpected IF evaluator")
    else:
        require(not checks, "Unexpected math instruction-level grades")
    return {"correct": int(verdict == "pass"), "eos": int(item["finish_reason"] == "eos"),
            "token_cap": int(item["finish_reason"] == "token_cap"),
            "unclosed_think": int(unclosed_think(item["checker_response"])),
            "generated_tokens": tokens, "content_ok": int(all(checks)) if checks else None,
            "think_format_ok": int(expected) if domain == "if" else None,
            "passed_instructions": sum(checks), "instructions": len(checks)}


def read_evaluation(directory, expected, root, rows, data_hash, stage, engine_profile=None,
                    frozen_spec_sha=None, candidate_name=None):
    manifest = read_json(directory / "manifest.json")
    summary = read_json(directory / "summary.json")
    raw_runtime = read_json(directory / "runtime.json")
    protocol = manifest["protocol"]
    engine = protocol.get("engine")
    if engine is None:
        require(engine_profile in (None, "hf"), "Explicit evaluation engine does not match HF")
        runtime = runtime_key(raw_runtime)
    else:
        require(engine_profile in local_vllm.PROFILES and engine.get("profile") == engine_profile,
                "vLLM evaluation needs an explicit matching spec engine profile")
        local_vllm.validate_protocol(protocol, stage, data_hash)
        validate_vllm_analysis_sources(protocol)
        runtime = local_vllm.validate_runtime(raw_runtime, protocol)
        require(stage != "final" or (is_sha(frozen_spec_sha) and manifest["frozen_final_spec_sha256"] == frozen_spec_sha
                and manifest["candidate"] == candidate_name
                and manifest["expected_runtime_sha256"] == object_hash(runtime)), "Final result differs from its externally frozen spec")
        require(stage != "dev" or (is_sha(manifest["dev_spec_sha256"])
                and manifest["dev_candidate_sha256"] == vllm_dev_candidate_sha(expected)
                and manifest["candidate"] == candidate_name), "Development result differs from its pinned candidate identity")
    phash, mhash = object_hash(protocol), object_hash(manifest)
    repeats = 1 if stage == "dev" else 8
    require(manifest["schema_version"] == 1 and protocol["data_sha256"] == data_hash
            and manifest["comparison_protocol_sha256"] == phash
            and protocol["math_samples_per_prompt"] == repeats and protocol["if_samples_per_prompt"] == 1,
            "Incorrect comparison protocol or sampling")
    if stage == "final":
        require(all(protocol[key] == val for key, val in FINAL_DECODER.items()), "Final decoder policy differs")
    identity = read_candidate_artifacts(expected, manifest["artifacts"], root, strict_base=engine is not None)
    settings = {"data_sha256", "math_samples_per_prompt", "if_samples_per_prompt",
                "math_max_new_tokens", "if_max_new_tokens", "max_prompt_tokens", "seed",
                "math_temperature", "if_temperature", "top_p", "top_k", "batch_sizes",
                "enable_thinking", "thinking_prefix_policy", "evaluation_code_sha256", "verifier_code_sha256",
                "tokenizer_identity", "scorer_identity", "stop_token_ids", "attention_backend_policy",
                "allocator_environment", "checker_input", "resume_policy"}
    require(settings <= protocol.keys() and all(is_sha(protocol[k]) for k in
            ("evaluation_code_sha256", "verifier_code_sha256"))
            and all(type(protocol["batch_sizes"][domain]) is int and protocol["batch_sizes"][domain] > 0
                    for domain in DOMAINS), "Incomplete frozen decoder/scorer protocol")
    task_list = make_tasks(list(rows.values()), repeats)
    tasks = {task["request_id"]: task for task in task_list}
    if engine is None:
        planned = {task["request_id"]: (seed, [item["request_id"] for item in batch])
                   for batch, seed in planned_batches(task_list, protocol["batch_sizes"], protocol["seed"]) for task in batch}
    else:
        plan = local_vllm.validate_plan(read_json(directory / "request-plan.json"), manifest, task_list)
        rhash = object_hash(runtime)
        require(summary["engine_profile"] == engine_profile and summary["runtime_sha256"] == rhash
                and summary["request_plan_sha256"] == manifest["request_plan_sha256"]
                and summary["responses_sha256"] == file_hash(directory / "responses.jsonl"),
                "vLLM runtime, request plan, or response file differs from summary")
        state = read_json(directory / "state.json")
        require(state["phase"] == "complete" and state["manifest_sha256"] == mhash, "Uncommitted vLLM result")
        observed_adapter = manifest["artifacts"]["adapter"]
        require(manifest["artifacts"]["evaluated_adapter_policy"] == (local_vllm.ADAPTER if observed_adapter else None)
                and manifest["artifacts"]["model_content_sha256"] == object_hash(manifest["artifacts"]["model"]["files"])
                and (not observed_adapter or manifest["artifacts"]["adapter_base_sha256"] ==
                     manifest["artifacts"]["model_content_sha256"]), "vLLM adapter precision or base identity differs")
        planned = {}
        for index, chunk in local_vllm.committed(directory, manifest, runtime, plan, complete=True):
            batch = plan[index]
            ids = [r["request_id"] for r in batch]
            for req, raw_item in zip(batch, chunk["rows"], strict=True):
                planned[req["request_id"]] = (index, ids, req, raw_item)
    require(summary["manifest_sha256"] == mhash and summary["status"] == "complete"
            and summary["resolved_responses"] == summary["expected_responses"] == len(tasks),
            "Evaluation incomplete or summary identity mismatch")
    attempts, results, actual = {}, {}, defaultdict(dict)
    with (directory / "responses.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = parse_json(line)
            key = item["request_id"]
            require(key in tasks and key not in results and type(item["attempt"]) is int
                    and item["attempt"] == attempts.get(key, 0) + 1, "Unknown, duplicate or out-of-order request")
            attempts[key] = item["attempt"]
            task, source = tasks[key], tasks[key]["row"]
            domain, sample = source["domain"], item["sample_index"]
            require(item["manifest_sha256"] == mhash and item["row_sha256"] == task["row_sha256"]
                    and type(sample) is int and sample == task["sample_index"]
                    and item["id"] == source["id"] and item["domain"] == domain
                    and item["prompt"] == source["prompt"]
                    and is_sha(item["prompt_token_ids_sha256"]), "Response differs from frozen input, manifest or batch plan")
            if engine is None:
                require((item["batch_seed"], item["batch_request_ids"]) == planned[key], "HF batch seed or request order differs")
            else:
                index, ids, req, raw_item = planned[key]
                require("batch_seed" not in item and item["attempt"] == 1 and item["request_status"] == "resolved"
                        and item["engine_profile"] == engine_profile and item["runtime_sha256"] == rhash
                        and (item["chunk_index"], item["batch_request_ids"]) == (index, ids)
                        and item["request_seed"] == req["seed"]
                        and item["prompt_token_ids_sha256"] == req["prompt_token_ids_sha256"]
                        and item["prompt_tokens"] == len(req["prompt_token_ids"])
                        and item["checker_prefix"] == req["checker_prefix"]
                        and item["generation_template_suffix"] == req["template_suffix"]
                        and all(item[k] == raw_item[k] for k in ("generated_token_ids", "finish_reason",
                              "engine_request_id", "engine_finish_reason", "engine_stop_reason")),
                        "vLLM response differs from request seed, prompt, or committed trajectory")
            if item["request_status"] == "interrupted":
                require(item["verification"]["status"] == "interrupted" and item["finish_reason"] == "wall_time_limit",
                        "Inconsistent interrupted response")
                continue
            require(item["request_status"] == "resolved"
                    and item["max_new_tokens"] == protocol[f"{domain}_max_new_tokens"], "Invalid response status or cap")
            require(item["checker_response"] == item["checker_prefix"] + item["response_without_terminal_eos"],
                    "Checker input disagrees with template prefix and generated text")
            scored = score_item(item, source, runtime["resolved_stop_token_ids"])
            scored["finish_reason"] = item["finish_reason"]
            results[key] = actual[str(source["id"])][sample] = scored
    require(results.keys() == tasks.keys(), "Missing resolved responses")

    per_group = defaultdict(list)
    question_scores = {}
    for key, row in rows.items():
        group = row["domain"], benchmark(row)
        samples = actual[key]
        per_group[group].extend(samples.values())
        question_scores[key] = sum(x["correct"] for x in samples.values()) / len(samples)
    report = {"benchmarks": {}, "domains": {}, "manifest_sha256": mhash,
              "responses_sha256": file_hash(directory / "responses.jsonl"), "identity": identity}
    if engine is not None:
        report["request_plan_sha256"] = manifest["request_plan_sha256"]
    for (domain, name), items in sorted(per_group.items()):
        group = f"{domain}/{name}"
        count = sum((r["domain"], benchmark(r)) == (domain, name) for r in rows.values())
        metrics = descriptive(items, count)
        prior = summary["datasets"][group]
        require(prior["expected_responses"] == prior["resolved_responses"] == prior["scored_responses"] == len(items)
                and prior["unscored_responses"] == prior["missing_responses"] == 0
                and prior["correct_responses"] == metrics["correct_responses"], "Scores or counts disagree with summary")
        checks = {"accuracy": metrics["accuracy"],
                  "instruction_level_accuracy": metrics.get("strict_instruction_accuracy", {}).get("rate"),
                  "mean_generated_tokens": sum(item["generated_tokens"] for item in items) / len(items),
                  "finish_reasons": dict(Counter(item["finish_reason"] for item in items))}
        require(all(prior[key] == val for key, val in checks.items() if key in prior),
                "Response diagnostics disagree with evaluator summary")
        report["benchmarks"][group] = metrics
    require(report["benchmarks"].keys() == summary["datasets"].keys(), "Summary benchmark inventory mismatch")
    for domain in DOMAINS:
        group = [key for key, row in rows.items() if row["domain"] == domain]
        report["domains"][domain] = descriptive([item for key in group for item in actual[key].values()], len(group))
        if domain == "if":
            report["domains"][domain]["strict_if_accuracy"] = report["domains"][domain]["accuracy"]
    return phash, runtime, question_scores, report


def descriptive(items, questions):
    result = {"questions": questions, "responses": len(items),
              "correct_responses": sum(item["correct"] for item in items)}
    result["accuracy"] = result["correct_responses"] / len(items)
    for field in ("eos", "token_cap", "unclosed_think", "content_ok", "think_format_ok"):
        values = [item[field] for item in items if item[field] is not None]
        if values:
            result[field] = {"count": sum(values), "n": len(values), "rate": sum(values) / len(values)}
    num, den = (sum(item[field] for item in items) for field in ("passed_instructions", "instructions"))
    if den:
        result["strict_instruction_accuracy"] = {"correct": num, "n": den, "rate": num / den}
    return result


def cluster_strata(rows):
    """Union source aliases and exact duplicate prompts within benchmark strata."""
    parents = {key: key for key in rows}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    aliases = {}
    for key, row in rows.items():
        identity = [("prompt", object_hash(row["prompt"]))]
        if is_sha(row.get("prompt_hash")):
            identity.append(("source_prompt_hash", row["prompt_hash"]))
        provenance = row.get("source") or row.get("provenance") or {}
        source_id = provenance.get("source_id")
        if source_id is not None:
            # Source IDs may be row offsets reused by independent benchmark datasets.
            identity.append(("source", row["domain"], benchmark(row), str(source_id)))
        for alias in identity:
            prior = aliases.setdefault(alias, key)
            parents[find(key)] = find(prior)
    strata, cluster_scope = defaultdict(lambda: defaultdict(list)), {}
    for key, row in rows.items():
        scope = row["domain"], benchmark(row)
        cluster = find(key)
        require(cluster_scope.setdefault(cluster, scope) == scope,
                "A shared prompt spans benchmark strata; freeze a cross-stratum cluster policy before reporting")
        strata[scope][cluster].append(key)
    return strata


def paired_scores(rows, question_scores, draws, seed, stage="dev"):
    require(type(draws) is int and draws > 0 and type(seed) is int and seed >= 0, "Invalid bootstrap settings")
    require(question_scores and all(scores.keys() == rows.keys() for scores in question_scores.values()),
            "Paired roster has unequal question support")
    rng = random.Random(seed)
    strata = cluster_strata(rows)
    exact, samples, sizes = {}, {}, {}
    names = list(question_scores)
    for scope, clusters in sorted(strata.items()):
        groups = [sorted(keys) for keys in sorted(clusters.values())]
        lengths = [len(keys) for keys in groups]
        sizes[scope] = sum(lengths)
        totals = [tuple(sum(question_scores[name][key] for key in keys) for name in names)
                  for keys in groups]
        columns = list(zip(*totals))
        exact[scope] = [sum(column) / sizes[scope] for column in columns]
        sampled_columns = [[] for _ in names]
        for _ in range(draws):
            picked = rng.choices(range(len(groups)), k=len(groups))
            denominator = sum(lengths[index] for index in picked)
            for column, sampled in zip(columns, sampled_columns, strict=True):
                sampled.append(sum(column[index] for index in picked) / denominator)
        samples[scope] = sampled_columns
    for domain in DOMAINS:
        scopes = [scope for scope in strata if scope[0] == domain]
        weights = {scope: 1 if stage == "final" else sizes[scope] for scope in scopes}
        n = sum(weights.values())
        require(n > 0, "Both domains are required for a macro comparison")
        exact[domain] = [sum(weights[scope] * exact[scope][i] for scope in scopes) / n for i in range(len(names))]
        samples[domain] = [
            [sum(weights[scope] * samples[scope][i][j] for scope in scopes) / n for j in range(draws)]
            for i in range(len(names))
        ]
    exact["domain_mean"] = [(m + f) / 2 for m, f in zip(exact["math"], exact["if"], strict=True)]
    samples["domain_mean"] = [[(m + f) / 2 for m, f in zip(maths, ifs, strict=True)]
                              for maths, ifs in zip(samples["math"], samples["if"], strict=True)]
    return exact, samples, {f"{d}/{b}": {"questions": sizes[d, b], "clusters": len(groups)}
                            for (d, b), groups in sorted(strata.items())}


def interval(value, draws):
    ordered = sorted(draws)

    def quantile(probability):
        index = probability * (len(ordered) - 1)
        low, high = math.floor(index), math.ceil(index)
        return ordered[low] + (index - low) * (ordered[high] - ordered[low])

    return {"estimate": float(value), "ci95": [quantile(.025), quantile(.975)]}


def build_report(spec_path, frozen_final_sha=None):
    spec_sha = file_hash(spec_path)
    spec = read_json(spec_path)
    stage = spec["stage"]
    require(stage in {"dev", "final"}, "Unsupported reporting stage")
    if stage == "final":
        require(is_sha(frozen_final_sha) and spec_sha == frozen_final_sha
                and is_sha(spec.get("protocol_sha256")) and is_sha(spec.get("runtime_sha256")),
                "Final report requires the externally frozen roster/spec, protocol and runtime hashes")
    root = spec_path.resolve().parent
    if spec.get("engine_profile") in local_vllm.PROFILES:
        if stage == "dev":
            local_vllm.validate_development_data(root / spec["data"], spec["data_sha256"])
        else:
            validate_vllm_final_roster(spec, root)
            for expected in spec["candidates"].values():
                manifest = read_json(root / expected["evaluation"] / "manifest.json")
                protocol = manifest["protocol"]
                local_vllm.validate_protocol(protocol, "final", spec["data_sha256"])
                require(object_hash(protocol) == spec["protocol_sha256"], "Final candidate protocol differs from frozen spec")
                validate_vllm_analysis_sources(protocol)
    rows = read_inputs(root / spec["data"], spec["data_sha256"], stage)
    models, scores = {}, {}
    protocol_hash, common_runtime, common_plan = None, None, None
    roster = spec["candidates"]
    require(isinstance(roster, dict) and len(roster) >= 2, "A paired report needs at least two candidates")
    seen_evaluations = set()
    for name, expected in roster.items():
        directory = (root / expected["evaluation"]).resolve()
        require(directory not in seen_evaluations, "Evaluation directory listed twice")
        seen_evaluations.add(directory)
        protocol, runtime, scores[name], models[name] = read_evaluation(
            directory, expected, root, rows, spec["data_sha256"], stage, spec.get("engine_profile"),
            spec_sha, name)
        if protocol_hash is None:
            protocol_hash, common_runtime = protocol, runtime
            common_plan = models[name].get("request_plan_sha256")
        require(protocol == protocol_hash and runtime == common_runtime, "Comparison uses mixed protocols or backends")
        require(models[name].get("request_plan_sha256") == common_plan, "Comparison uses differing vLLM request plans")
    require(spec.get("protocol_sha256", protocol_hash) == protocol_hash
            and spec.get("runtime_sha256", object_hash(common_runtime)) == object_hash(common_runtime),
            "Protocol or runtime differs from the frozen reporting spec")
    trained = [model["identity"]["training_identity"] for model in models.values()
               if "training_identity" in model["identity"]]
    require(not trained or all(x == trained[0] for x in trained), "Mixed training schedules, sources or backends")
    draws, seed = spec.get("bootstrap_draws", 2000), spec.get("bootstrap_seed", 1701)
    exact, boot, strata = paired_scores(rows, scores, draws, seed, stage)
    for index, model in enumerate(models.values()):
        for domain in DOMAINS:
            values = model["domains"][domain]
            values["pooled_question_accuracy"] = values["accuracy"]
            values["accuracy"] = exact[domain][index]
            if domain == "if":
                values["strict_if_accuracy"] = values["accuracy"]
    display = lambda metric: "/".join(metric) if isinstance(metric, tuple) else metric
    names = list(models)
    for i, name in enumerate(names):
        models[name]["scores"] = {display(key): interval(values[i], boot[key][i]) for key, values in exact.items()}
    contrasts = [{"candidate": names[i], "reference": names[j],
                  "difference": {display(key): interval(values[i] - values[j], (a - b for a, b in zip(boot[key][i], boot[key][j], strict=True)))
                                 for key, values in exact.items()}}
                 for i, j in combinations(range(len(names)), 2)]
    return {"schema_version": 1, "stage": stage, "spec_sha256": spec_sha, "data_sha256": spec["data_sha256"],
            "comparison_protocol_sha256": protocol_hash, "runtime": common_runtime,
            "runtime_sha256": object_hash(common_runtime), "strata": strata, "results": models, "paired": contrasts,
            "dev_rank_by_domain_mean": sorted(names, key=lambda n: -models[n]["scores"]["domain_mean"]["estimate"])
            if stage == "dev" else None,
            "estimand": ("Mean correctness across draws per question; equal benchmark weights within domains "
                         "and equal domain weights (each benchmark 1/4). Not pass@8."
                         if stage == "final" else
                         "Mean correctness per question; question-weighted within domain; equal-domain macro."),
            "uncertainty": {"draws": draws, "seed": seed, "interval": "Percentile, paired question-cluster bootstrap within benchmarks",
                            "conditional_on": "Observed training seed/models and fixed decoding draws; not training-seed uncertainty"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-final-spec-sha256")
    args = parser.parse_args()
    result = build_report(args.spec, args.frozen_final_spec_sha256)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
