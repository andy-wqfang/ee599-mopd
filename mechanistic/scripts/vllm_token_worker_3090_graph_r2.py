#!/usr/bin/env python3
"""RTX 3090 vLLM 0.32 development timing worker. No tokenizer or grader."""
import argparse
import os
from pathlib import Path
import platform
import shutil
from collections import Counter
import sys
import time

try:
    from . import vllm_token_worker as common
except ImportError:
    import vllm_token_worker as common

PILOT_SHA, EOS, VOCAB = common.PILOT_SHA, common.EOS, common.VOCAB
DOMAIN, SAMPLING, STOP_SMOKE = common.DOMAIN, common.SAMPLING, common.STOP_SMOKE
read, atomic = common.read, common.atomic
object_hash, file_hash = common.object_hash, common.file_hash
request_seed = common.request_seed
checked_chunk, chunk_path = common.checked_chunk, common.chunk_path

PURPOSE = "development-only-vllm-032-rtx3090-full-decode-graph-cost-pilot"
VERSION = "0.32.0"
TORCH_VERSION = "2.13.0+cu130"
HARDWARE = {"device": "RTX 3090", "compute_capability": [8, 6], "gpu_memory_class_gib": 24,
            "torch": TORCH_VERSION, "cuda": "13.0"}
# Admit the same two ordered 32-request domain chunks as the HF and A100
# timing plans. The local engine can schedule at most sixteen concurrently.
SETTINGS = dict(common.SETTINGS, max_num_seqs=16, gpu_memory_utilization=.88)
del SETTINGS["enable_extensible_kv_cache"]  # introduced after v0.32
GRAPH_CONFIG = dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                    cudagraph_capture_sizes=[1, 2, 4, 8, 16], max_cudagraph_capture_size=16,
                    cudagraph_num_of_warmups=1, cudagraph_specialize_lora=False)
SETTINGS.update(enforce_eager=False, compilation_config=GRAPH_CONFIG)


def disk_guard(out):
    if shutil.disk_usage(out).free < 4 * 1024**3:
        raise RuntimeError("Disk reserve below 4 GiB; stop without retry")


def verify_graph(config, capacity, captured):
    require_sizes = GRAPH_CONFIG["cudagraph_capture_sizes"]
    if (config.mode.value != 0 or config.cudagraph_mode.name != "FULL_DECODE_ONLY"
        or config.cudagraph_capture_sizes != require_sizes or config.max_cudagraph_capture_size != 16
        or config.cudagraph_num_of_warmups != 1 or config.cudagraph_specialize_lora
        or not isinstance(capacity, int) or capacity < 16 * 10240
        or captured < len(require_sizes)):
        raise RuntimeError("Resolved CUDA graph profile, capture count or post-capture KV capacity mismatch")


def check_plan(manifest):
    protocol = manifest["protocol"]
    if (protocol["purpose"] != PURPOSE or
        protocol["engine"] != {"name": "vllm", "version": VERSION, "settings": SETTINGS} or
        manifest["protocol_sha256"] != object_hash(protocol)):
        raise ValueError("Not the RTX 3090 development timing protocol")
    # This reuses only contract validation for the canonical 64 requests, not
    # the A100 execution settings. The local plan identity is checked above.
    portable = dict(protocol, purpose=common.PURPOSE,
                    engine={"name": "vllm", "version": common.VERSION, "settings": common.SETTINGS})
    return common.check_plan({"protocol": portable, "protocol_sha256": object_hash(portable)})


def verify_resolved_settings(engine, config, torch):
    if (config.cache_config.cache_dtype != "bfloat16" or
        config.scheduler_config.max_num_seqs != SETTINGS["max_num_seqs"] or
        config.cache_config.enable_prefix_caching):
        raise RuntimeError("Unexpected resolved KV or scheduler configuration")
    specs = engine.collective_rpc("get_kv_cache_spec")
    if (not specs or not all(worker_specs for worker_specs in specs) or
        any(spec.dtype != torch.bfloat16 for worker_specs in specs for spec in worker_specs.values())):
        raise RuntimeError("Expected BF16 cache tensors in every worker KV spec")


def run(out):
    started = time.monotonic()
    manifest = read(out / "pilot-manifest.json")
    plan = check_plan(manifest)
    manifest_id = object_hash(manifest)
    if (manifest["protocol"]["hardware"] != HARDWARE or
        manifest["protocol"]["sources"]["worker"] != file_hash(Path(__file__)) or
        manifest["protocol"]["sources"]["a100_worker_helpers"] != file_hash(Path(common.__file__))):
        raise ValueError("Worker source does not match plan")
    disk_guard(out)
    os.environ["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1"
    import importlib.metadata as md
    import pynvml
    import torch
    import vllm
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.compilation.counter import compilation_counter
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

    dispatch_counts = Counter()
    replay_sizes = Counter()
    original_replay = ModelCudaGraphManager.run_fullgraph

    def track_full_replay(self, desc):
        result = original_replay(self, desc)
        dispatch_counts["FULL"] += 1
        replay_sizes[str(desc.num_tokens)] += 1
        return result

    ModelCudaGraphManager.run_fullgraph = track_full_replay
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import RequestOutputKind

    if (sys.prefix == sys.base_prefix or vllm.__version__ != VERSION or
        torch.__version__ != TORCH_VERSION or torch.version.cuda != "13.0"):
        raise RuntimeError("Expected isolated vLLM 0.32.0 and Torch 2.13.0+cu130")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one visible BF16 GPU")
    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 1:
        raise RuntimeError("Pilot memory sampling requires one physical GPU")
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    props = torch.cuda.get_device_properties(0)
    if ("RTX 3090" not in props.name or not 23 <= props.total_memory / (1024**3) < 25 or
        tuple(torch.cuda.get_device_capability()) != (8, 6)):
        raise RuntimeError(f"Expected one RTX 3090 24 GiB GPU, got {props}")
    other_compute_pids = [p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle) if p.pid != os.getpid()]
    if other_compute_pids:
        raise RuntimeError(f"RTX 3090 already has active compute processes: {other_compute_pids}")
    packages = {d.metadata["Name"]: d.version for d in md.distributions()}
    install_receipt = Path(sys.prefix) / "install-receipt.json"
    runtime = dict(python=sys.version, executable=sys.executable, platform=platform.platform(), libc=list(platform.libc_ver()),
                   cuda=torch.version.cuda, gpu=props.name, capability=list(torch.cuda.get_device_capability()),
                   gpu_total_bytes=props.total_memory, driver=str(pynvml.nvmlSystemGetDriverVersion()),
                   gpu_uuid=str(pynvml.nvmlDeviceGetUUID(handle)), packages=packages,
                   install_receipt_sha256=file_hash(install_receipt) if install_receipt.is_file() else None,
                   vllm_record_sha256=object_hash(md.distribution("vllm").read_text("RECORD")),
                   torch_record_sha256=object_hash(md.distribution("torch").read_text("RECORD")),
                   environment={k: v for k, v in os.environ.items()
                                if k.startswith(("VLLM_", "CUDA_", "TORCH_", "NCCL_", "TRITON_", "PYTORCH_", "LD_"))
                                or k in {"XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "HF_HOME", "PYTHONHASHSEED"}})
    runtime_id = object_hash(runtime)
    runtime_path = out / "worker-runtime.json"
    if runtime_path.exists() and read(runtime_path) != runtime:
        raise ValueError("Refusing to resume with a different worker runtime")
    atomic(runtime_path, runtime)
    pending = []
    for index, batch in enumerate(plan):
        path = chunk_path(out, index)
        if path.exists():
            checked_chunk(path, index, batch, manifest_id, runtime_id)
        else:
            pending.append((index, batch))
    if not pending:
        return

    artifacts = manifest["artifacts"]
    adapter = artifacts["adapter"]
    lora = LoRARequest("pilot", 1, adapter["path"]) if adapter else None
    settings = dict(SETTINGS)
    if adapter:
        settings.update(enable_lora=True, max_loras=1, max_lora_rank=16, lora_dtype="bfloat16")
    load_started = time.monotonic()
    prior_captures = compilation_counter.num_cudagraph_captured
    with common.gpu_memory(handle, pynvml) as memory:
        engine = LLM(model=artifacts["model"]["path"], **settings)
    if engine.model_config.dtype != torch.bfloat16 or engine.model_config.get_vocab_size() != VOCAB:
        raise RuntimeError("Unexpected engine dtype or vocab")
    configured_defaults = engine.llm_engine.input_processor.generation_config_fields
    renderer_eos = engine.renderer.get_eos_token_id()  # None with skipped tokenizer.
    probe_params = SamplingParams(**SAMPLING)
    probe_params.update_from_generation_config(configured_defaults, renderer_eos)
    effective_stops = set(probe_params.stop_token_ids)
    if probe_params.eos_token_id is not None:
        effective_stops.add(probe_params.eos_token_id)
    if engine.model_config.get_diff_sampling_param() or effective_stops != {EOS}:
        raise RuntimeError(f"Unexpected implicit sampling defaults or stop set: {effective_stops}")
    executor_config = engine.llm_engine.vllm_config
    cache = executor_config.cache_config
    verify_resolved_settings(engine, executor_config, torch)
    graph = executor_config.compilation_config
    captured = compilation_counter.num_cudagraph_captured - prior_captures
    verify_graph(graph, cache.kv_cache_size_tokens, captured)
    disk_guard(out)
    atomic(out / f"startup-{time.time_ns()}.json",
           dict(startup_seconds=time.monotonic() - started, load_seconds=time.monotonic() - load_started,
                device_peak_bytes_sampled=max(memory, default=None), nvml_interval_seconds=.1,
                cache_block_size=cache.block_size, cache_num_gpu_blocks=cache.num_gpu_blocks,
                cache_capacity_tokens=cache.kv_cache_size_tokens, resolved_kv_dtype="torch.bfloat16",
                max_num_seqs=executor_config.scheduler_config.max_num_seqs,
                graph_mode=graph.cudagraph_mode.name, graph_compilation_mode=graph.mode.value,
                graph_capture_sizes=graph.cudagraph_capture_sizes, graph_count_captured=captured,
                graph_during_startup_dispatch_counts=dict(dispatch_counts),
                runtime_sha256=runtime_id, manifest_sha256=manifest_id,
                effective_stop_token_ids=sorted(effective_stops), renderer_eos_token_id=renderer_eos))

    # Run before timed chunks, record separately, and never fold into grades.
    smoke_started = time.monotonic()
    request = plan[0][0]
    smoke_prompt = TokensPrompt(prompt_token_ids=request["prompt_token_ids"])
    smoke_parameters = [SamplingParams(**SAMPLING, max_tokens=cap, temperature=.6, seed=request["seed"],
                                       allowed_token_ids=[token], output_kind=RequestOutputKind.FINAL_ONLY)
                        for token, cap, _ in STOP_SMOKE]
    smoke_outputs = engine.generate([smoke_prompt] * len(STOP_SMOKE), smoke_parameters, lora_request=lora, use_tqdm=False)
    if len(smoke_outputs) != len(STOP_SMOKE):
        raise ValueError("Unexpected stop smoke output count")
    smoke_rows = []
    for (token, cap, expected), output in zip(STOP_SMOKE, smoke_outputs):
        item = common.checked_completion(request, output, adapter)
        ids = list(item.token_ids)
        smoke_rows.append(dict(expected_ids=[token], ids=ids, cap=cap, expected_finish=expected,
                               engine_finish=item.finish_reason, engine_stop=item.stop_reason,
                               matched=ids == [token] and common.stop_classification(
                                   ids, cap, item.finish_reason, item.stop_reason) == expected))
    atomic(out / f"stop-smoke-{time.time_ns()}.json",
           dict(rows=smoke_rows, wall_seconds=time.monotonic() - smoke_started,
                manifest_sha256=manifest_id, runtime_sha256=runtime_id))
    if not all(row["matched"] for row in smoke_rows):
        raise ValueError("Raw stop/special-token smoke failed, no scoring chunks generated")

    for index, batch in pending:
        disk_guard(out)
        dispatch_counts.clear()
        replay_sizes.clear()
        cap, temperature = DOMAIN[batch[0]["domain"]]
        prompts = [TokensPrompt(prompt_token_ids=r["prompt_token_ids"]) for r in batch]
        params = [SamplingParams(**SAMPLING, max_tokens=cap, temperature=temperature, seed=r["seed"],
                                 output_kind=RequestOutputKind.FINAL_ONLY) for r in batch]
        prev = common.preemptions(engine)
        with common.gpu_memory(handle, pynvml) as memory:
            before = time.monotonic()
            outputs = engine.generate(prompts, params, lora_request=lora, use_tqdm=False)
            elapsed = time.monotonic() - before
        after = common.preemptions(engine)
        disk_guard(out)
        atomic(out / f"graph-dispatch-{index}.json", dict(
            index=index, dispatch_counts=dict(dispatch_counts), replay_sizes=dict(replay_sizes),
            manifest_sha256=manifest_id,
            runtime_sha256=runtime_id, graph_count_captured_total=compilation_counter.num_cudagraph_captured))
        if len(outputs) != len(batch):
            raise ValueError("Engine output count does not match chunk")
        rows = []
        for request, result in zip(batch, outputs):
            item = common.checked_completion(request, result, adapter)
            tokens = list(item.token_ids)
            rows.append(dict(request_id=request["request_id"], seed=request["seed"],
                             prompt_token_ids_sha256=request["prompt_token_ids_sha256"],
                             generated_token_ids=tokens, engine_request_id=result.request_id,
                             engine_finish_reason=item.finish_reason, engine_stop_reason=item.stop_reason,
                             finish_reason=common.stop_classification(tokens, cap, item.finish_reason, item.stop_reason)))
        content = dict(index=index, rows=rows, generation_seconds=elapsed, device_peak_bytes_sampled=max(memory, default=None),
                       nvml_interval_seconds=.1, preemptions=after - prev if prev is not None and after is not None else None,
                       manifest_sha256=manifest_id, runtime_sha256=runtime_id)
        atomic(chunk_path(out, index), {"content": content, "content_sha256": object_hash(content)})
        print(f"{batch[0]['domain']} chunk committed in {elapsed:.3f} s", flush=True)
        if dispatch_counts["FULL"] < 1:
            raise RuntimeError("No actual v2 FULL graph replay in timed chunk")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
