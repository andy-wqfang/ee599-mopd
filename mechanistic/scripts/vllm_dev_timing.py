#!/usr/bin/env python3
"""Prepare, run, and grade the pinned development-only decoder cost pilot."""
import argparse
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

try:
    from . import evaluate_domains as hf, vllm_token_worker as worker
except ImportError:
    import evaluate_domains as hf
    import vllm_token_worker as worker

DATA = hf.ROOT / "data" / "dev-decoder-cost-pilot.jsonl"
TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


class WorkerFailed(RuntimeError):
    """Do not retry a worker-reported error under the same run identity."""


def check_model(model):
    config = worker.read(model / "config.json")
    generation_path = model / "generation_config.json"
    eos_ids = [config.get("eos_token_id")]
    if generation_path.exists():
        eos_ids.append(worker.read(generation_path).get("eos_token_id"))
    if any(eos not in (worker.EOS, [worker.EOS]) for eos in eos_ids):
        raise ValueError("Checkpoint must declare only evaluator EOS 128012")
    if (config.get("architectures") != ["SmolLM3ForCausalLM"] or
        config.get("vocab_size") != worker.VOCAB or
        config.get("dtype", config.get("torch_dtype")) != "bfloat16" or
        config.get("max_position_embeddings", 0) < worker.SETTINGS["max_model_len"] or
        config.get("quantization_config") or not list(model.glob("model*.safetensors"))):
        raise ValueError("Expected a local unquantized BF16 SmolLM3 safetensors model")
    from safetensors import safe_open
    for shard in sorted(model.glob("model*.safetensors")):
        with safe_open(shard, framework="np") as tensors:
            if not tensors.keys() or any(tensors.get_slice(k).get_dtype() != "BF16" for k in tensors.keys()):
                raise ValueError(f"Expected only BF16 model weights: {shard.name}")
    return hf.artifact_identity(model)


def check_adapter(adapter, expected_base, expected_model_sha, actual_model_sha):
    config = worker.read(adapter / "adapter_config.json")
    if (not expected_base or expected_model_sha != actual_model_sha or
        config.get("base_model_name_or_path") != expected_base):
        raise ValueError("Adapter base declaration or supplied verified base-model hash does not match")
    rejected = ("use_dora", "use_rslora", "modules_to_save", "rank_pattern", "alpha_pattern",
                "lora_bias", "fan_in_fan_out", "layers_to_transform", "layers_pattern", "target_parameters",
                "trainable_token_indices", "alora_invocation_tokens", "layer_replication", "exclude_modules",
                "megatron_config", "use_qalora", "ensure_weight_tying")
    if (config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM" or
        config.get("r") != 16 or config.get("bias") != "none" or
        set(config.get("target_modules") or ()) != TARGETS or any(config.get(k) for k in rejected)):
        raise ValueError("Expected a standard native rank-16 LoRA on the seven frozen projections")
    from safetensors import safe_open
    with safe_open(adapter / "adapter_model.safetensors", framework="np") as weights:
        keys = weights.keys()
        if not keys or any(weights.get_slice(key).get_dtype() not in {"BF16", "F32"} or
                           len(weights.get_slice(key).get_shape()) != 2 or
                           not ((key.endswith(".lora_A.weight") and weights.get_slice(key).get_shape()[0] == 16) or
                                (key.endswith(".lora_B.weight") and weights.get_slice(key).get_shape()[1] == 16))
                           for key in keys):
            raise ValueError("Unexpected adapter tensor names, dtype, or rank")
    return hf.artifact_identity(adapter, adapter=True)


def load_context(args):
    from transformers import AutoTokenizer
    from src.verifiers import Verifier
    if hf.file_hash(DATA) != worker.PILOT_SHA:
        raise ValueError("The pinned development-only pilot data changed")
    verifier = Verifier(args.upstream_root)
    rows = hf.load_data(DATA, verifier)
    if Counter(r["domain"] for r in rows) != {"math": 4, "if": 32}:
        raise ValueError("Unexpected timing roster")
    tasks = hf.make_tasks(rows, 8)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    native = tokenizer if args.tokenizer.resolve() == args.model.resolve() else AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False)
    if (native.eos_token_id != worker.EOS or tokenizer.eos_token_id != worker.EOS or
        native.get_vocab() != tokenizer.get_vocab() or native.special_tokens_map != tokenizer.special_tokens_map or
        not tokenizer.chat_template):
        raise ValueError("Incompatible tokenizer vocabulary, special tokens, EOS, or missing student template")
    policy = dict(enable_thinking=True, max_prompt_tokens=2048, thinking_prefix_policy="restore-template-think-prefix")
    encoded = {str(row["id"]): hf.encode_prompt(tokenizer, row, SimpleNamespace(**policy)) for row in rows}
    plan = []
    for batch, _ in hf.planned_batches(tasks, {"math": 32, "if": 32}, 1701):
        chunk = []
        for task in batch:
            row = task["row"]
            ids, prefix, suffix = encoded[str(row["id"])]
            key = task["request_id"]
            chunk.append(dict(request_id=key, domain=row["domain"], row_sha256=task["row_sha256"],
                              sample_index=task["sample_index"], prompt_token_ids=ids,
                              prompt_token_ids_sha256=hf.object_hash(ids), seed=worker.request_seed(key),
                              checker_prefix=prefix, template_suffix=suffix))
        plan.append(chunk)
    model = check_model(args.model)
    model_content_hash = hf.object_hash(model["files"])
    adapter = check_adapter(args.adapter, args.adapter_expected_base, args.adapter_base_sha256,
                            model_content_hash) if args.adapter else None
    protocol = dict(purpose=worker.PURPOSE, data_sha256=worker.PILOT_SHA,
                    engine=dict(name="vllm", version=worker.VERSION, settings=worker.SETTINGS),
                    sampling=worker.SAMPLING, per_domain={k: list(v) for k, v in worker.DOMAIN.items()},
                    stop_smoke=worker.STOP_SMOKE,
                    seed_formula="int(SHA256(canonical JSON [1701, request_id])[:15],16)",
                    plan=plan, template_policy=policy, eos_token_id=worker.EOS,
                    tokenizer=hf.tokenizer_identity(args.tokenizer),
                    tokenizer_vocab_sha256=hf.object_hash(tokenizer.get_vocab()),
                    chat_template_sha256=hf.object_hash(tokenizer.chat_template),
                    grader_runtime={"python": sys.version, "transformers": importlib.metadata.version("transformers"),
                                    "tokenizers": importlib.metadata.version("tokenizers"), "NLTK_DATA": os.getenv("NLTK_DATA")},
                    scorer=hf.scorer_identity(args.upstream_root), sources=dict(
                        orchestrator=hf.file_hash(Path(__file__)), worker=hf.file_hash(Path(worker.__file__)),
                        hf_helpers=hf.file_hash(Path(hf.__file__)), grader=hf.file_hash(hf.ROOT / "src" / "verifiers.py")))
    manifest = dict(schema_version=1, protocol=protocol, protocol_sha256=hf.object_hash(protocol),
                    artifacts=dict(model=model, model_content_sha256=model_content_hash, adapter=adapter,
                                   adapter_expected_base=args.adapter_expected_base, adapter_base_sha256=args.adapter_base_sha256))
    worker.check_plan(manifest)
    return manifest, tasks, tokenizer, verifier


def run_worker(args, deadline):
    exe = args.vllm_python.absolute()
    # Do not resolve the venv symlink, as that bypasses pyvenv.cfg.
    cfg = exe.parent.parent / "pyvenv.cfg"
    if (not cfg.is_file() or not exe.is_file() or exe.parent.parent.resolve() == Path(sys.prefix).resolve() or
        "include-system-site-packages = false" not in cfg.read_text().lower()):
        raise ValueError("Pass the separate isolated vLLM venv's bin/python")
    env = {key: os.environ[key] for key in ("HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES")
           if key in os.environ}
    cache_dir = exe.parent.parent / "pilot-cache"
    cache_dir.mkdir(exist_ok=True)
    env.update(PATH=f"{exe.parent}:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TRANSFORMERS_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
               VLLM_ENABLE_V1_MULTIPROCESSING="0", PYTHONHASHSEED="0", VLLM_USE_FLASHINFER_SAMPLER="0",
               XDG_CACHE_HOME=str(cache_dir), VLLM_CACHE_ROOT=str(cache_dir / "vllm"),
               HF_HOME=str(cache_dir / "hf"), TRITON_CACHE_DIR=str(cache_dir / "triton"),
               TORCHINDUCTOR_CACHE_DIR=str(cache_dir / "torchinductor"))
    if (args.output / "worker-failed.json").exists():
        raise ValueError("Prior worker failed; retain its artifacts and use a new output directory after review")
    if time.monotonic() >= deadline:
        raise subprocess.TimeoutExpired(str(exe), args.max_wall_seconds)
    with (args.output / "worker.log").open("a", encoding="utf-8") as log:
        proc = subprocess.Popen([str(exe), str(Path(worker.__file__).resolve()), "--output", str(args.output.resolve())],
                                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if proc.wait(timeout=max(0., deadline - time.monotonic())):
                message = f"Worker exited {proc.returncode}; see worker.log"
                worker.atomic(args.output / "worker-failed.json", {"returncode": proc.returncode, "message": message})
                raise WorkerFailed(message)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def grade(args, manifest, tasks, tokenizer, verifier, started, prepare_seconds):
    start_grade = time.monotonic()
    manifest_id = hf.object_hash(manifest)
    runtime_id = hf.object_hash(worker.read(args.output / "worker-runtime.json"))
    task_for = {t["request_id"]: t for t in tasks}
    terminal, timings = {}, {}
    for index, batch in enumerate(manifest["protocol"]["plan"]):
        chunk = worker.checked_chunk(worker.chunk_path(args.output, index), index, batch, manifest_id, runtime_id)
        domain_timing = timings[batch[0]["domain"]] = {k: chunk[k] for k in (
            "generation_seconds", "device_peak_bytes_sampled", "preemptions", "nvml_interval_seconds")}
        token_count = sum(len(r["generated_token_ids"]) for r in chunk["rows"])
        domain_timing.update(generated_tokens=token_count, generated_tokens_per_second=token_count / chunk["generation_seconds"],
                             finish_reasons=dict(Counter(r["finish_reason"] for r in chunk["rows"])))
        for request, response in zip(batch, chunk["rows"]):
            key = request["request_id"]
            task = task_for[key]
            reason, tokens = response["finish_reason"], response["generated_token_ids"]
            raw = tokenizer.decode(tokens, skip_special_tokens=False)
            text = tokenizer.decode(tokens[:-1] if tokens[-1] == worker.EOS else tokens, skip_special_tokens=False)
            checker = request["checker_prefix"] + text
            if reason == "engine_disagrees":
                verification = {"status": "engine_stop_error", "reason": "Raw IDs and engine finish disagree", "score": None}
            else:
                verification = verifier.verify(task["row"], checker).to_dict()
            terminal[key] = dict(response, manifest_sha256=manifest_id, runtime_sha256=runtime_id, engine="vllm",
                                 purpose=worker.PURPOSE, request_status="resolved", row_sha256=task["row_sha256"],
                                 id=task["row"]["id"], domain=request["domain"], sample_index=task["sample_index"],
                                 generated_tokens=len(tokens), raw_response=raw, response_without_terminal_eos=text,
                                 checker_response=checker, checker_prefix=request["checker_prefix"],
                                 generation_template_suffix=request["template_suffix"], verification=verification)
    status = "complete" if all(r["verification"]["status"] in {"pass", "fail"} for r in terminal.values()) else "complete_with_errors"
    worker.atomic(args.output / "pilot-graded.json", list(terminal.values()))
    summary = hf.summary(tasks, terminal, terminal, manifest_id, time.monotonic() - started, status)
    summary.update(purpose=worker.PURPOSE, engine="vllm", sealed_stage3_compatible=False,
                   protocol_sha256=manifest["protocol_sha256"], worker_runtime_sha256=runtime_id,
                   prepare_seconds=prepare_seconds, grading_export_seconds=time.monotonic() - start_grade, chunks=timings)
    worker.atomic(args.output / "pilot-summary.json", summary)
    return 0 if status == "complete" else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True, help="The frozen local student tokenizer")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--adapter-expected-base")
    p.add_argument("--adapter-base-sha256", help="Independently verified content SHA-256 of the adapter's training base")
    p.add_argument("--upstream-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--vllm-python", type=Path)
    p.add_argument("--max-wall-seconds", type=float, default=900.)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--grade-only", action="store_true")
    args = p.parse_args()
    if args.prepare_only and args.grade_only or not (0 < args.max_wall_seconds < float("inf")):
        p.error("Choose one mode and a positive finite runtime")
    if not (args.prepare_only or args.grade_only or args.vllm_python):
        p.error("--vllm-python is required to generate")
    if args.adapter is None and (args.adapter_expected_base or args.adapter_base_sha256):
        p.error("Adapter provenance flags require --adapter")
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "pilot-manifest.json"
    with hf.output_lock(args.output):
        def interrupt(*_):
            raise KeyboardInterrupt("Pilot interrupted")
        signal.signal(signal.SIGTERM, interrupt)
        try:
            manifest, tasks, tokenizer, verifier = load_context(args)
            if path.exists():
                if not (args.resume or args.grade_only) or worker.read(path) != manifest:
                    raise ValueError("Existing manifest; require matching --resume or --grade-only")
            elif args.grade_only or list(args.output.glob("raw-chunk-*.json")):
                raise ValueError("No pilot manifest for existing trajectories")
            else:
                worker.atomic(path, manifest)
            prepare_seconds = time.monotonic() - started
            print(json.dumps({"purpose": worker.PURPOSE, "model_content_sha256": manifest["artifacts"]["model_content_sha256"],
                              "protocol_sha256": manifest["protocol_sha256"], "prepare_seconds": prepare_seconds}), flush=True)
            if args.prepare_only:
                return 0
            if not args.grade_only:
                run_worker(args, started + args.max_wall_seconds)
            return grade(args, manifest, tasks, tokenizer, verifier, started, prepare_seconds)
        except (Exception, KeyboardInterrupt) as exc:
            worker.atomic(args.output / f"failure-{time.time_ns()}.json",
                          {"status": "interrupted" if isinstance(exc, (KeyboardInterrupt, subprocess.TimeoutExpired)) else "failed",
                           "type": type(exc).__name__, "message": str(exc)})
            raise


if __name__ == "__main__":
    raise SystemExit(main())
