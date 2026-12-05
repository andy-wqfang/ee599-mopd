#!/usr/bin/env python3
"""RTX 3090 vLLM 0.32 Stage 3 token worker. No tokenizer, data loader or grader."""
import argparse
import os
from pathlib import Path
import platform
import sys
import time

try:
    from . import vllm_token_worker as common, vllm_stage3_contract as contract, vllm_token_worker_3090 as local
    from . import vllm_stage3_lease as lease
except ImportError:
    import vllm_token_worker as common
    import vllm_stage3_contract as contract
    import vllm_token_worker_3090 as local
    import vllm_stage3_lease as lease

EOS, VOCAB = common.EOS, common.VOCAB
DOMAIN, SAMPLING, STOP_SMOKE = common.DOMAIN, common.SAMPLING, common.STOP_SMOKE
read, atomic = common.read, common.atomic
object_hash, file_hash = common.object_hash, common.file_hash
chunk_path = common.chunk_path
VERSION, TORCH_VERSION = local.VERSION, local.TORCH_VERSION

def run(out):
    manifest = read(out / "manifest.json")
    protocol = manifest["protocol"]
    if protocol["engine"]["profile"] == contract.GRAPH_PROFILE:
        contract.graph.enable_environment()
        contract.graph.reference.disk_guard(out)
        with contract.graph.Recorder() as recorder:
            return generate(out, manifest, recorder)
    return generate(out, manifest, None)


def generate(out, manifest, recorder):
    started = time.monotonic()
    protocol = manifest["protocol"]
    profile = protocol["engine"]["profile"]
    plan = contract.validate_plan(read(out / "request-plan.json"), manifest)
    manifest_id = object_hash(manifest)
    contract.validate_protocol(protocol, protocol["stage"], protocol["data_sha256"])
    if (manifest["comparison_protocol_sha256"] != object_hash(protocol) or
        protocol["sources"]["worker"] != file_hash(Path(__file__)) or
        protocol["sources"]["contract"] != file_hash(Path(contract.__file__)) or
        protocol["sources"]["pilot_worker_helpers"] != file_hash(Path(common.__file__)) or
        protocol["sources"]["pilot_3090_helpers"] != file_hash(Path(local.__file__)) or
        protocol["sources"]["graph_replay"] != file_hash(Path(contract.graph.__file__)) or
        protocol["sources"]["graph_r2_reference"] != file_hash(Path(contract.graph.reference.__file__)) or
        protocol["lease_source_sha256"] != file_hash(Path(lease.__file__))):
        raise ValueError("Worker source does not match the Stage 3 manifest")
    compiler = Path(sys.prefix) / "bin" / "gcc"
    if not compiler.is_file() or file_hash(compiler) != protocol["compiler_sha256"]:
        raise ValueError("Worker compiler differs from the Stage 3 protocol")
    artifacts = manifest["artifacts"]
    contract.validate_checkpoint_layout(artifacts["model"], "full")
    if artifacts["adapter"] is not None:
        contract.validate_checkpoint_layout(artifacts["adapter"], "lora")
    import importlib.metadata as md
    import pynvml
    import torch
    import vllm
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import RequestOutputKind

    if (sys.prefix == sys.base_prefix or vllm.__version__ != VERSION or
        torch.__version__ != TORCH_VERSION or torch.version.cuda != "13.0"):
        raise RuntimeError("Expected isolated vLLM 0.32.0 and Torch 2.13.0+cu130")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one visible BF16 GPU")
    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 1:
        raise RuntimeError("Stage 3 memory sampling requires one physical GPU")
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
    runtime = dict(engine_profile=profile, compiler_sha256=file_hash(compiler),
                   resolved_stop_token_ids=[EOS], chat_template_sha256=protocol["chat_template_sha256"],
                   tokenizer_vocab_sha256=protocol["tokenizer_vocab_sha256"],
                   python=sys.version, executable=sys.executable, platform=platform.platform(), libc=list(platform.libc_ver()),
                   cuda=torch.version.cuda, gpu=props.name, capability=list(torch.cuda.get_device_capability()),
                   gpu_total_bytes=props.total_memory, driver=str(pynvml.nvmlSystemGetDriverVersion()),
                   gpu_uuid=str(pynvml.nvmlDeviceGetUUID(handle)), packages=packages,
                   install_receipt_sha256=file_hash(install_receipt) if install_receipt.is_file() else None,
                   vllm_record_sha256=object_hash(md.distribution("vllm").read_text("RECORD")),
                   torch_record_sha256=object_hash(md.distribution("torch").read_text("RECORD")),
                   environment={k: v for k, v in os.environ.items()
                                if k.startswith(("VLLM_", "CUDA_", "TORCH_", "NCCL_", "TRITON_", "PYTORCH_", "LD_"))
                                or k in {"XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "HF_HOME", "PYTHONHASHSEED"}})
    contract.validate_runtime(runtime, protocol)
    runtime_id = object_hash(runtime)
    if manifest["expected_runtime_sha256"] is not None and runtime_id != manifest["expected_runtime_sha256"]:
        raise ValueError("Actual worker runtime differs from the externally frozen spec")
    runtime_path = out / "runtime.json"
    if runtime_path.exists() and read(runtime_path) != runtime:
        raise ValueError("Refusing to resume with a different worker runtime")
    atomic(runtime_path, runtime)
    committed = sum(1 for _ in contract.committed(out, manifest, runtime, plan))
    if committed == len(plan):
        return

    adapter = artifacts["adapter"]
    lora = LoRARequest("stage3", 1, adapter["path"]) if adapter else None
    settings = dict(protocol["engine"]["settings"])
    if adapter:
        settings.update(enable_lora=True, max_loras=1, max_lora_rank=16, lora_dtype="bfloat16")
    load_started = time.monotonic()
    contract.verify_load_snapshot(artifacts, manifest["artifact_load_snapshot"])
    # The launcher owns the immutable scratch directory. A worker-side
    # rehash narrows the check/load window and catches same-size in-place
    # updates even on filesystems with a coarse timestamp tick.
    for key in ("model", "adapter"):
        if artifacts[key]:
            for name, pinned in artifacts[key]["files"].items():
                path = Path(artifacts[key]["path"]) / name
                if path.stat().st_size != pinned["bytes"] or file_hash(path) != pinned["sha256"]:
                    raise ValueError("Checkpoint bytes differ immediately before model load")
    contract.verify_load_snapshot(artifacts, manifest["artifact_load_snapshot"])
    with common.gpu_memory(handle, pynvml) as memory:
        engine = LLM(model=artifacts["model"]["path"], **settings)
    contract.verify_load_snapshot(artifacts, manifest["artifact_load_snapshot"])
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
    local.verify_resolved_settings(engine, executor_config, torch)
    graph_startup = recorder.startup(executor_config) if recorder else None
    startup_seconds = time.monotonic() - started
    load_seconds = time.monotonic() - load_started
    peak_startup = max(memory, default=None)
    smoke_started = time.monotonic()
    smoke_prompt = TokensPrompt(prompt_token_ids=contract.SMOKE_IDS)
    request = {"prompt_token_ids": contract.SMOKE_IDS}
    smoke_parameters = [SamplingParams(**SAMPLING, max_tokens=cap, temperature=.6, seed=1701,
                                       allowed_token_ids=[token], output_kind=RequestOutputKind.FINAL_ONLY)
                        for token, cap, _ in STOP_SMOKE]
    smoke_outputs = engine.generate([smoke_prompt] * len(STOP_SMOKE), smoke_parameters, lora_request=lora, use_tqdm=False)
    # Native LoRA may be loaded lazily at the first smoke request.
    contract.verify_load_snapshot(artifacts, manifest["artifact_load_snapshot"])
    if len(smoke_outputs) != len(STOP_SMOKE):
        raise ValueError("Unexpected stop smoke output count")
    smoke_rows = []
    for (token, cap, expected), output in zip(STOP_SMOKE, smoke_outputs, strict=True):
        item = common.checked_completion(request, output, adapter)
        ids = list(item.token_ids)
        smoke_rows.append(dict(ids=ids, engine_finish=item.finish_reason, engine_stop=item.stop_reason,
                               matched=ids == [token] and common.stop_classification(
                                   ids, cap, item.finish_reason, item.stop_reason) == expected))
    evidence_path = out / f"evidence-{time.time_ns()}.json"
    atomic(evidence_path, dict(startup_seconds=startup_seconds, load_seconds=load_seconds,
           startup_peak_bytes_sampled=peak_startup, cache_block_size=cache.block_size,
           cache_num_gpu_blocks=cache.num_gpu_blocks, cache_capacity_tokens=cache.kv_cache_size_tokens,
           resolved_kv_dtype="torch.bfloat16", max_num_seqs=executor_config.scheduler_config.max_num_seqs,
           effective_stop_token_ids=sorted(effective_stops), renderer_eos_token_id=renderer_eos,
           smoke_prompt_token_ids=contract.SMOKE_IDS, smoke_rows=smoke_rows,
           smoke_seconds=time.monotonic() - smoke_started, manifest_sha256=manifest_id,
           runtime_sha256=runtime_id, native_adapter=bool(adapter), graph_startup=graph_startup))
    if not all(row["matched"] for row in smoke_rows):
        raise ValueError("Raw stop/special-token smoke failed; no scored generation")
    evidence = {"name": evidence_path.name, "sha256": file_hash(evidence_path)}

    for index in range(committed, len(plan)):
        if recorder:
            contract.graph.reference.disk_guard(out)
            recorder.reset()
        batch = plan[index]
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
                       manifest_sha256=manifest_id, runtime_sha256=runtime_id, evidence=evidence)
        if recorder:
            content["graph_replay"] = recorder.proof()
            contract.graph.reference.disk_guard(out)
        atomic(chunk_path(out, index), {"content": content, "content_sha256": object_hash(content)})
        if recorder and content["preemptions"] != 0:
            raise RuntimeError("Graph R2 preempted or did not report zero preemptions; no retries")
        if any(row["finish_reason"] == "engine_disagrees" for row in rows):
            raise ValueError("Committed raw trajectory has an unexpected stop; no retry")
        print(f"{batch[0]['domain']} chunk committed in {elapsed:.3f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-lease-fd", type=int, required=True)
    args = parser.parse_args()
    lease.verify_gpu_lease(args.gpu_lease_fd)
    run(args.output)
