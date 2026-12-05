#!/usr/bin/env python3
"""Resumable, bounded GPU evaluation of local base models or LoRA checkpoints.

All generations use the input chat messages unchanged. The manifest freezes
decoding, token limits, template behavior, checker code, and evaluation data.
Errors remain explicit/unscored; a final accuracy is withheld if any expected
request is missing or unscorable. No hub downloads or training occur here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def object_hash(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def artifact_identity(directory, adapter=False):
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError(f"Missing local model directory: {directory}")
    patterns = ("adapter_config.json", "adapter_model*.safetensors", "adapter_model*.bin") if adapter else (
        "config.json", "generation_config.json", "model*.safetensors", "model*.index.json",
        "pytorch_model*.bin", "pytorch_model*.index.json", "tokenizer*", "special_tokens_map.json", "chat_template*")
    files = sorted({p for pattern in patterns for p in directory.glob(pattern) if p.is_file()})
    if not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise ValueError(f"No local weight files in {directory}")
    return {"path": str(directory), "files": {p.name: {"bytes": p.stat().st_size, "sha256": file_hash(p)} for p in files}}


def tokenizer_identity(directory):
    directory = Path(directory).resolve()
    files = sorted({p for pattern in ("tokenizer*", "special_tokens_map.json", "chat_template*", "config.json")
                    for p in directory.glob(pattern) if p.is_file()})
    if not files:
        raise ValueError(f"No local tokenizer files in {directory}")
    return {"path": str(directory), "files": {p.name: file_hash(p) for p in files}}


def scorer_identity(upstream_root):
    """Freeze scorer source, including uncommitted edits, and dependency versions."""
    from src.verifiers import resolve_ifbench_checkout
    root = Path(upstream_root).resolve() / "evals" / "verifier"
    files = sorted(root.rglob("*.py")) if root.exists() else []
    versions = {}
    for name in ("ifbench", "math-verify", "latex2sympy2-extended", "sympy", "nltk", "langdetect", "immutabledict"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    external = None
    checkout = resolve_ifbench_checkout(Path(upstream_root).resolve())
    loaded_registry = sys.modules.get("ifbench.instructions_registry")
    package = Path(loaded_registry.__file__).resolve().parent if loaded_registry else (checkout / "ifbench" if checkout else None)
    if package is not None:
        external = {"package_path": str(package), "source_files": {
            str(p.relative_to(package)).replace("\\", "/"): file_hash(p) for p in sorted(package.rglob("*.py"))}}
        if checkout:
            try:
                external["git_revision"] = subprocess.check_output(
                    ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
            except (OSError, subprocess.CalledProcessError):
                external["git_revision"] = None
    nemotron = Path(upstream_root).resolve() / "training/third_party/verifiable-instructions/verifiable_instructions"
    nemotron_source = {str(p.relative_to(nemotron)).replace("\\", "/"): file_hash(p)
                       for p in sorted(nemotron.rglob("*.py"))} if nemotron.exists() else {}
    return {"source_files": {str(p.relative_to(root)).replace("\\", "/"): file_hash(p) for p in files},
            "dependency_versions": versions, "ifbench": external, "nemotron_source_files": nemotron_source}


@contextmanager
def output_lock(output):
    path = output / "evaluation.lock"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("hostname") != socket.gethostname():
            raise RuntimeError("Output lock belongs to another host; inspect it before resuming")
        try:
            os.kill(int(previous["pid"]), 0)
        except ProcessLookupError:
            path.unlink()
        else:
            raise RuntimeError("Another evaluation process still owns this output directory")
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "hostname": socket.gethostname()}, stream)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def load_data(path, verifier):
    records, seen, problems = [], set(), []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("id"), (str, int)):
            raise ValueError(f"Line {line_number}: stable id required")
        key = str(row["id"])
        if key in seen:
            raise ValueError(f"Duplicate evaluation ID: {key}")
        seen.add(key)
        if row.get("domain") not in {"math", "if"}:
            raise ValueError(f"Unknown domain at {key}")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"{key}: prompt must be a nonempty chat-message list")
        if any(not isinstance(m, dict) or not isinstance(m.get("role"), str) or not isinstance(m.get("content"), str) for m in prompt):
            raise ValueError(f"{key}: malformed chat message")
        result = verifier.support(row)
        if result.status != "supported":
            problems.append({"id": key, "support": result.to_dict()})
        records.append(row)
    if not records:
        raise ValueError("Evaluation data is empty")
    if problems:
        raise ValueError("Unsupported evaluator/schema preflight: " + canonical(problems))
    return records


def make_tasks(records, math_samples):
    tasks = []
    for domain in ("math", "if"):
        for row in records:
            if row["domain"] != domain:
                continue
            for sample_index in range(math_samples if domain == "math" else 1):
                tasks.append({"request_id": object_hash([str(row["id"]), sample_index]),
                              "row_sha256": object_hash(row), "sample_index": sample_index, "row": row})
    return tasks


def planned_batches(tasks, batch_sizes, seed):
    result = []
    for domain in ("math", "if"):
        subset = [task for task in tasks if task["row"]["domain"] == domain]
        batch_size = batch_sizes[domain]
        for start in range(0, len(subset), batch_size):
            batch = subset[start:start + batch_size]
            batch_seed = int(object_hash([seed, domain, start, [t["request_id"] for t in batch]])[:15], 16)
            result.append((batch, batch_seed))
    return result


def read_existing(path, tasks, manifest_hash):
    expected = {task["request_id"]: task for task in tasks}
    latest, terminal, seen_attempts = {}, {}, set()
    if not path.exists():
        return latest, terminal
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Incomplete/corrupt output line {line_number}; preserve and repair before resume") from exc
            key = item["request_id"]
            if key not in expected or item["row_sha256"] != expected[key]["row_sha256"] or item["manifest_sha256"] != manifest_hash:
                raise ValueError("Existing records do not match the frozen evaluation manifest/data")
            attempt_key = (key, item["attempt"])
            if attempt_key in seen_attempts or key in terminal:
                raise ValueError("Duplicate request/attempt or records after a terminal request")
            seen_attempts.add(attempt_key)
            if item["attempt"] != latest.get(key, {}).get("attempt", 0) + 1:
                raise ValueError("Noncontiguous attempt sequence")
            latest[key] = item
            if item["request_status"] != "interrupted":
                terminal[key] = item
    return latest, terminal


def summary(tasks, terminal, latest, manifest_hash, elapsed, status, error=None):
    groups = defaultdict(list)
    for task in tasks:
        row = task["row"]
        dataset = str(row.get("dataset") or row.get("data_source") or row.get("evaluator") or row["domain"])
        groups[(row["domain"], dataset)].append(task)
    datasets = {}
    for (domain, name), selected in groups.items():
        items = [terminal[t["request_id"]] for t in selected if t["request_id"] in terminal]
        counts = Counter(i["verification"]["status"] for i in items)
        passed = counts["pass"]
        scored = counts["pass"] + counts["fail"]
        valid = len(items) == len(selected) and scored == len(selected)
        instruction_checks = [v for i in items for v in i["verification"].get("constraint_results", [])]
        datasets[f"{domain}/{name}"] = {
            "domain": domain, "dataset": name, "expected_responses": len(selected),
            "resolved_responses": len(items), "scored_responses": scored,
            "correct_responses": passed, "missing_responses": len(selected) - len(items),
            "unscored_responses": len(items) - scored, "verification_statuses": dict(counts),
            "accuracy": passed / len(selected) if valid else None,
            "conservative_lower_bound": passed / len(selected),
            "instruction_level_accuracy": sum(instruction_checks) / len(instruction_checks) if valid and instruction_checks else None,
            "finish_reasons": dict(Counter(i["finish_reason"] for i in items)),
            "mean_generated_tokens": sum(i.get("generated_tokens", 0) for i in items) / len(items) if items else None,
        }
    domain_scores = {}
    for domain in ("math", "if"):
        values = [v["accuracy"] for v in datasets.values() if v["domain"] == domain]
        domain_scores[domain] = sum(values) / len(values) if values and all(v is not None for v in values) else None
    present = [domain_scores[d] for d in ("math", "if") if any(t["row"]["domain"] == d for t in tasks)]
    return {
        "schema_version": 1, "status": status, "manifest_sha256": manifest_hash,
        "expected_responses": len(tasks), "resolved_responses": len(terminal),
        "interrupted_requests": sum(v["request_status"] == "interrupted" for v in latest.values()),
        "invocation_elapsed_seconds": elapsed, "datasets": datasets, "domain_macro_accuracy": domain_scores,
        "overall_domain_macro_accuracy": sum(present) / len(present) if present and all(v is not None for v in present) else None,
        "error": error,
        "scoring_policy": "Accuracy withheld if any expected request is missing/unscored; no checker errors dropped from denominator.",
    }


def encode_prompt(tokenizer, row, args):
    kwargs = {"add_generation_prompt": True, "enable_thinking": args.enable_thinking}
    encoded = tokenizer.apply_chat_template(row["prompt"], tokenize=True, **kwargs)
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    ids = list(encoded)
    if not 1 <= len(ids) <= args.max_prompt_tokens:
        raise ValueError(f"Prompt {row['id']} has {len(ids)} tokens; truncation/drop prohibited")
    rendered = tokenizer.apply_chat_template(row["prompt"], tokenize=False, **kwargs)
    without = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=False, enable_thinking=args.enable_thinking)
    suffix = rendered[len(without):] if rendered.startswith(without) else ""
    checker_prefix = ""
    if args.thinking_prefix_policy != "generated-only":
        pattern = r"<think>\s*(?:</think>\s*)?$" if args.thinking_prefix_policy == "restore-template-think-prefix" else r"<think>\s*$"
        match = re.search(pattern, suffix, re.IGNORECASE)
        checker_prefix = match.group() if match else ""
    return ids, checker_prefix, suffix


def run(args):
    started = time.monotonic()
    stop_requested = [False]
    deadline = started + args.max_wall_seconds
    for signame in ("SIGINT", "SIGTERM"):
        if hasattr(signal, signame):
            signal.signal(getattr(signal, signame), lambda *_: stop_requested.__setitem__(0, True))
    expired = lambda: stop_requested[0] or time.monotonic() >= deadline
    args.output.mkdir(parents=True, exist_ok=True)
    from src.verifiers import Verifier
    verifier = Verifier(args.upstream_root)
    try:
        records = load_data(args.data, verifier)
    except Exception as exc:
        write_json(args.output / "preflight.json", {"status": "failed", "type": type(exc).__name__, "reason": str(exc)})
        raise
    tasks = make_tasks(records, args.samples_per_prompt)
    allocator_environment = {key: os.environ.get(key) for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")}
    protocol = {"data_sha256": file_hash(args.data), "math_samples_per_prompt": args.samples_per_prompt,
        "if_samples_per_prompt": 1, "seed": args.seed, "batch_sizes": args.batch_sizes,
        "math_max_new_tokens": args.math_max_new_tokens, "if_max_new_tokens": args.if_max_new_tokens,
        "max_prompt_tokens": args.max_prompt_tokens, "math_temperature": args.math_temperature,
        "if_temperature": args.if_temperature, "top_p": args.top_p, "top_k": 20,
        "attention_backend_policy": args.attention_backend,
        "allocator_environment": allocator_environment,
        "enable_thinking": args.enable_thinking, "thinking_prefix_policy": args.thinking_prefix_policy,
        "stop_token_ids": args.stop_token_id, "evaluation_code_sha256": file_hash(Path(__file__)),
        "verifier_code_sha256": file_hash(ROOT / "src" / "verifiers.py"),
        "scorer_identity": scorer_identity(args.upstream_root),
        "tokenizer_identity": tokenizer_identity(args.tokenizer or args.model),
        "checker_input": "Generated response excluding terminal EOS; preserve special tokens; optionally restore an exact template-provided open or empty-closed think prefix. Never synthesize or normalize one.",
        "resume_policy": "Regenerate full deterministic planned batch; only wall-interrupted requests may have another attempt; no retry of checker/generation errors."}
    if args.preflight_only:
        write_json(args.output / "preflight.json", {"status": "verifier_preflight_passed", "rows": len(records), "expected_responses": len(tasks), "protocol": protocol})
        return 0
    with output_lock(args.output):
        identity = {"model": artifact_identity(args.model), "adapter": artifact_identity(args.adapter, True) if args.adapter else None}
        manifest = {"schema_version": 1, "protocol": protocol, "artifacts": identity,
                    "comparison_protocol_sha256": object_hash(protocol), "upstream_root": str(args.upstream_root.resolve())}
        try:
            manifest["upstream_commit"] = subprocess.check_output(["git", "-C", str(args.upstream_root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            manifest["upstream_commit"] = None
        manifest_path = args.output / "manifest.json"
        if manifest_path.exists():
            if not args.resume:
                raise FileExistsError("Evaluation output exists; use --resume to verify and continue")
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Resume refused: model, data, code, or protocol changed")
        else:
            if (args.output / "responses.jsonl").exists():
                raise ValueError("Responses exist without a manifest")
            write_json(manifest_path, manifest)
        manifest_hash = object_hash(manifest)
        latest, terminal = read_existing(args.output / "responses.jsonl", tasks, manifest_hash)
        status, failure = "running", None
        def save_summary():
            write_json(args.output / "summary.json", summary(tasks, terminal, latest, manifest_hash, time.monotonic() - started, status, failure))
        save_summary()
        if len(terminal) == len(tasks):
            status = "complete" if all(i["verification"]["status"] in {"pass", "fail"} for i in terminal.values()) else "complete_with_errors"
            save_summary()
            return 0 if status == "complete" else 1
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, StoppingCriteria, StoppingCriteriaList
            from src.device import attention_backends, attention_context
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("Evaluation requires a visible accelerator with BF16 support")
            if expired():
                status = "stopped_time_limit"; save_summary(); return 2
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model, local_files_only=True)
            if not tokenizer.chat_template:
                raise ValueError("Frozen tokenizer chat template is required")
            if args.tokenizer and args.tokenizer.resolve() != args.model.resolve():
                native_tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
                if native_tokenizer.get_vocab() != tokenizer.get_vocab() or native_tokenizer.special_tokens_map != tokenizer.special_tokens_map:
                    raise ValueError("Common student tokenizer is incompatible with model token IDs")
                del native_tokenizer
            tokenizer.padding_side = "left"
            encoded = {str(row["id"]): encode_prompt(tokenizer, row, args) for row in records}
            eos_ids = args.stop_token_id or ([tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [])
            if not eos_ids:
                raise ValueError("Provide --stop-token-id; tokenizer has no EOS")
            pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
            model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
                attn_implementation="sdpa", low_cpu_mem_usage=True)
            if args.adapter:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False, local_files_only=True)
            model.requires_grad_(False); model.eval(); model.to("cuda")
            generation_backends = attention_backends(args.attention_backend, generation=True)
            if any(token < 0 or token >= model.config.vocab_size for token in eos_ids):
                raise ValueError("Stop token outside model vocabulary")
            runtime = {"versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft")},
                "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "hip": torch.version.hip,
                "resolved_stop_token_ids": eos_ids, "pad_token_id": pad,
                "model_generation_eos_token_id": model.generation_config.eos_token_id,
                "tokenizer_eos_token_id": tokenizer.eos_token_id,
                "tokenizer_special_tokens": tokenizer.all_special_tokens,
                "allocator_backend": torch.cuda.get_allocator_backend(), "allocator_environment": allocator_environment,
                "allowed_sdpa_backends": None if generation_backends is None else [str(value) for value in generation_backends],
                "chat_template_sha256": object_hash(tokenizer.chat_template),
                "tokenizer_vocab_sha256": object_hash(tokenizer.get_vocab())}
            runtime_path = args.output / "runtime.json"
            if runtime_path.exists() and json.loads(runtime_path.read_text()) != runtime:
                raise ValueError("Resume refused: runtime/tokenizer changed")
            write_json(runtime_path, runtime)
            class Deadline(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return torch.full((input_ids.shape[0],), expired(), dtype=torch.bool, device=input_ids.device)
            for batch, batch_seed in planned_batches(tasks, args.batch_sizes, args.seed):
                if all(task["request_id"] in terminal for task in batch):
                    continue
                if expired():
                    status = "stopped_time_limit"; break
                random.seed(batch_seed); torch.manual_seed(batch_seed); torch.cuda.manual_seed_all(batch_seed)
                domain = batch[0]["row"]["domain"]
                cap = args.math_max_new_tokens if domain == "math" else args.if_max_new_tokens
                temperature = args.math_temperature if domain == "math" else args.if_temperature
                prompts = [encoded[str(t["row"]["id"])][0] for t in batch]
                width = max(map(len, prompts))
                padded = torch.full((len(batch), width), pad, dtype=torch.long, device="cuda")
                attention = torch.zeros_like(padded)
                for index, ids in enumerate(prompts):
                    padded[index, -len(ids):] = torch.tensor(ids, device="cuda")
                    attention[index, -len(ids):] = 1
                generation_config = GenerationConfig(do_sample=True, temperature=temperature, top_p=args.top_p,
                    top_k=20, max_new_tokens=cap, min_new_tokens=0, num_beams=1, use_cache=True,
                    repetition_penalty=1.0, eos_token_id=eos_ids, pad_token_id=pad)
                batch_started = time.monotonic()
                generation_error = None
                torch.cuda.reset_peak_memory_stats()
                try:
                    with torch.inference_mode(), attention_context(generation_backends):
                        output = model.generate(input_ids=padded, attention_mask=attention,
                            generation_config=generation_config, cache_implementation="dynamic", logits_to_keep=1,
                            stopping_criteria=StoppingCriteriaList([Deadline()]), return_dict_in_generate=False).cpu()
                except Exception as exc:
                    output = None
                    generation_error = {"type": type(exc).__name__, "message": str(exc)}
                duration = time.monotonic() - batch_started
                peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
                peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024 * 1024)
                for index, task in enumerate(batch):
                    key, row = task["request_id"], task["row"]
                    if key in terminal:
                        continue
                    tokens = output[index, width:].tolist() if output is not None else []
                    eos_position = next((i for i, token in enumerate(tokens) if token in eos_ids), None)
                    if eos_position is not None:
                        tokens = tokens[:eos_position + 1]
                        reason = "eos"
                    elif generation_error:
                        reason = "generation_error"
                    elif len(tokens) >= cap:
                        reason = "token_cap"
                    elif expired():
                        reason = "wall_time_limit"
                    else:
                        reason = "other_stop"
                    raw = tokenizer.decode(tokens, skip_special_tokens=False)
                    text_tokens = tokens[:-1] if tokens and tokens[-1] in eos_ids else tokens
                    text = tokenizer.decode(text_tokens, skip_special_tokens=False)
                    _, checker_prefix, template_suffix = encoded[str(row["id"])]
                    checker_response = checker_prefix + text
                    if reason == "wall_time_limit":
                        verification = {"status": "interrupted", "score": None, "reason": "wall_time_limit"}
                    elif generation_error:
                        verification = {"status": "generation_error", "score": None, "reason": generation_error}
                    else:
                        verification = verifier.verify(row, checker_response).to_dict()
                    item = {"manifest_sha256": manifest_hash, "request_id": key, "row_sha256": task["row_sha256"],
                        "id": row["id"], "domain": domain, "dataset": row.get("dataset"),
                        "sample_index": task["sample_index"], "attempt": latest.get(key, {}).get("attempt", 0) + 1,
                        "request_status": "interrupted" if reason == "wall_time_limit" else "resolved",
                        "batch_seed": batch_seed, "batch_request_ids": [t["request_id"] for t in batch],
                        "prompt": row["prompt"], "prompt_tokens": len(prompts[index]),
                        "prompt_token_ids_sha256": object_hash(prompts[index]),
                        "generated_token_ids": tokens, "generated_tokens": len(tokens), "max_new_tokens": cap,
                        "raw_response": raw, "response_without_terminal_eos": text,
                        "checker_response": checker_response, "checker_prefix": checker_prefix,
                        "generation_template_suffix": template_suffix,
                        "finish_reason": reason, "verification": verification,
                        "batch_wall_seconds": duration, "batch_peak_allocated_mib": peak_allocated_mib,
                        "batch_peak_reserved_mib": peak_reserved_mib,
                        "recorded_at_utc": datetime.now(timezone.utc).isoformat()}
                    with (args.output / "responses.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(canonical(item) + "\n"); stream.flush(); os.fsync(stream.fileno())
                    latest[key] = item
                    if item["request_status"] == "resolved":
                        terminal[key] = item
                save_summary()
                print(canonical({"event": "evaluation_batch", "domain": domain, "batch_size": len(batch),
                    "resolved": len(terminal), "expected": len(tasks), "seconds": duration,
                    "peak_allocated_mib": peak_allocated_mib, "peak_reserved_mib": peak_reserved_mib}), flush=True)
                del padded, attention, output
                if generation_error:
                    raise RuntimeError("Generation failed; recorded affected requests: " + canonical(generation_error))
            else:
                if len(terminal) != len(tasks):
                    status = "stopped_time_limit" if expired() else "failed"
                    if status == "failed":
                        failure = {"type": "IncompleteEvaluation", "message": "Planned batches ended with unresolved requests"}
                else:
                    status = "complete" if all(i["verification"]["status"] in {"pass", "fail"} for i in terminal.values()) else "complete_with_errors"
        except Exception as exc:
            status = "failed"
            failure = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        finally:
            save_summary()
        return 0 if status == "complete" else (2 if status == "stopped_time_limit" else 1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, help="Common student tokenizer/template for all models; defaults to --model")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--upstream-root", type=Path, required=True)
    p.add_argument("--max-wall-seconds", type=float, default=3600)
    p.add_argument("--samples-per-prompt", type=int, default=8, help="Math repetitions; IF always uses one")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--math-batch-size", type=int)
    p.add_argument("--if-batch-size", type=int)
    p.add_argument("--seed", type=int, default=1701)
    p.add_argument("--math-max-new-tokens", type=int, default=4096)
    p.add_argument("--if-max-new-tokens", type=int, default=1024)
    p.add_argument("--max-prompt-tokens", type=int, default=2048)
    p.add_argument("--math-temperature", type=float, default=.6)
    p.add_argument("--if-temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=.95)
    p.add_argument("--stop-token-id", type=int, action="append")
    p.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--thinking-prefix-policy", choices=("generated-only", "restore-template-open-think", "restore-template-think-prefix"), default="restore-template-think-prefix")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--attention-backend", choices=("auto", "flash", "efficient", "math"), default="auto")
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()
    args.batch_sizes = {"math": args.batch_size if args.math_batch_size is None else args.math_batch_size,
                        "if": args.batch_size if args.if_batch_size is None else args.if_batch_size}
    if min(args.samples_per_prompt, args.batch_size, *args.batch_sizes.values(), args.math_max_new_tokens,
           args.if_max_new_tokens, args.max_prompt_tokens) < 1:
        p.error("Counts and token limits must be positive")
    if any(not math.isfinite(v) or v <= 0 for v in (args.max_wall_seconds, args.math_temperature, args.if_temperature)) or not 0 < args.top_p <= 1:
        p.error("Time and temperatures must be finite/positive; top_p must be in (0,1]")
    return args


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
