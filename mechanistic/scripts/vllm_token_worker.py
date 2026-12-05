#!/usr/bin/env python3
"""Isolated vLLM worker for the MOPD development timing pilot. No tokenizer or grader."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from threading import Event, Thread
import time

try:
    from .evaluate_domains import object_hash, file_hash
except ImportError:
    from evaluate_domains import object_hash, file_hash

PILOT_SHA = "8732f488c194cae51f60b08d4e5d93ff14152aa262f0955f4d84d03445c8c53b"
PURPOSE = "development-only-vllm-decoder-cost-pilot"
VERSION = "0.34.0"
EOS = 128012
VOCAB = 128256
DOMAIN = {"math": (8192, .6), "if": (1024, 1.)}
# Force known tokens on one dev prompt to test transport/stop behavior, not scores.
STOP_SMOKE = [[EOS, 2, "eos"], [EOS, 1, "eos"], [128002, 1, "token_cap"]]
SAMPLING = dict(n=1, top_k=20, top_p=.95, min_p=0., min_tokens=0,
                repetition_penalty=1., presence_penalty=0., frequency_penalty=0.,
                detokenize=False, ignore_eos=False, stop_token_ids=[EOS])
SETTINGS = dict(dtype="bfloat16", kv_cache_dtype="bfloat16", tensor_parallel_size=1,
                max_model_len=10240, max_num_seqs=32, max_num_batched_tokens=4096,
                enable_chunked_prefill=True, enable_prefix_caching=False,
                attention_config={"backend": "FLASH_ATTN"}, enforce_eager=True,
                enable_extensible_kv_cache=False, generation_config="vllm",
                skip_tokenizer_init=True, trust_remote_code=False,
                gpu_memory_utilization=.90,
                load_format="safetensors", disable_log_stats=False, seed=1701)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, value):
    # Leave a failed/aborted write on disk, but never treat it as committed.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def request_seed(request_id):
    return int(object_hash([1701, request_id])[:15], 16)


def check_ids(ids, limit):
    if not isinstance(ids, list) or not 1 <= len(ids) <= limit or any(
        type(i) is not int or not 0 <= i < VOCAB for i in ids
    ):
        raise ValueError("Empty, oversized, or invalid token IDs")


def check_plan(manifest):
    protocol = manifest["protocol"]
    if (protocol["purpose"] != PURPOSE or protocol["data_sha256"] != PILOT_SHA or
        protocol["engine"] != {"name": "vllm", "version": VERSION, "settings": SETTINGS} or
        protocol["sampling"] != SAMPLING or protocol["stop_smoke"] != STOP_SMOKE or
        protocol["per_domain"] != {k: list(v) for k, v in DOMAIN.items()} or
        manifest["protocol_sha256"] != object_hash(protocol)):
        raise ValueError("Not the pinned development timing plan")
    plan = protocol["plan"]
    if len(plan) != 2 or any(len(batch) != 32 for batch in plan):
        raise ValueError("Expected two fixed chunks of 32")
    seen = set()
    for domain, batch in zip(DOMAIN, plan):
        for request in batch:
            key = request["request_id"]
            ids = request["prompt_token_ids"]
            check_ids(ids, 2048)
            if (key in seen or request["domain"] != domain or
                request["prompt_token_ids_sha256"] != object_hash(ids) or
                request["seed"] != request_seed(key)):
                raise ValueError("Unexpected request in chunk")
            seen.add(key)
    return plan


def stop_classification(ids, cap, finish, stop_reason):
    check_ids(ids, cap)
    if EOS in ids[:-1]:
        return "engine_disagrees"
    if ids[-1] == EOS:
        return "eos" if finish == "stop" and stop_reason in (None, EOS) else "engine_disagrees"
    if len(ids) == cap and finish == "length" and stop_reason is None:
        return "token_cap"
    return "engine_disagrees"


def chunk_path(out, index):
    return out / f"raw-chunk-{index:02d}.json"


def checked_chunk(path, index, batch, manifest_id, runtime_id):
    chunk = read(path)
    content = chunk["content"]
    if (chunk["content_sha256"] != object_hash(content) or content["index"] != index or
        content["manifest_sha256"] != manifest_id or content["runtime_sha256"] != runtime_id or
        len(content["rows"]) != len(batch)):
        raise ValueError(f"Invalid committed chunk: {path}")
    for row, request in zip(content["rows"], batch):
        tokens = row["generated_token_ids"]
        cap = DOMAIN[request["domain"]][0]
        if (row["request_id"] != request["request_id"] or
            row["prompt_token_ids_sha256"] != request["prompt_token_ids_sha256"] or
            row["seed"] != request["seed"] or row["finish_reason"] != stop_classification(
                tokens, cap, row["engine_finish_reason"], row["engine_stop_reason"])):
            raise ValueError(f"Invalid committed row: {path}")
    return content


@contextmanager
def gpu_memory(handle, nvml):
    # Device-wide sampled memory covers worker/cache allocations, not only torch.
    stop = Event()
    samples = []
    def sample():
        while not stop.is_set():
            samples.append(nvml.nvmlDeviceGetMemoryInfo(handle).used)
            stop.wait(.1)
    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()


def preemptions(engine):
    values = [metric.value for metric in engine.get_metrics()
              if metric.name in {"vllm:num_preemptions", "vllm:num_preemptions_total"}]
    return sum(values) if values else None


def checked_completion(request, result, adapter):
    if list(result.prompt_token_ids) != request["prompt_token_ids"] or not result.finished or len(result.outputs) != 1:
        raise ValueError("Engine did not echo the exact prompt or returned malformed completions")
    if adapter and (not result.lora_request or result.lora_request.lora_int_id != 1):
        raise ValueError("Engine did not attach the requested native adapter")
    return result.outputs[0]


def run(out):
    started = time.monotonic()
    manifest = read(out / "pilot-manifest.json")
    plan = check_plan(manifest)
    manifest_id = object_hash(manifest)
    if manifest["protocol"]["sources"]["worker"] != file_hash(Path(__file__)):
        raise ValueError("Worker source does not match plan")
    import importlib.metadata as md
    import pynvml
    import torch
    import vllm
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import RequestOutputKind

    if sys.prefix == sys.base_prefix or vllm.__version__ != VERSION:
        raise RuntimeError("Expected pinned vLLM in its separate venv")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one visible BF16 GPU")
    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 1:
        raise RuntimeError("Pilot memory sampling requires one physical GPU")
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    props = torch.cuda.get_device_properties(0)
    if "A100" not in props.name or not 38 <= props.total_memory / (1024**3) < 42:
        raise RuntimeError(f"Expected A100 40 GiB, got {props}")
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
    with gpu_memory(handle, pynvml) as memory:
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
    cache = engine.llm_engine.vllm_config.cache_config
    if cache.cache_dtype != "bfloat16":
        raise RuntimeError("Unexpected engine KV dtype")
    atomic(out / f"startup-{time.time_ns()}.json",
           dict(startup_seconds=time.monotonic() - started, load_seconds=time.monotonic() - load_started,
                device_peak_bytes_sampled=max(memory, default=None), nvml_interval_seconds=.1,
                cache_block_size=cache.block_size, cache_num_gpu_blocks=cache.num_gpu_blocks,
                cache_capacity_tokens=cache.kv_cache_size_tokens,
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
        item = checked_completion(request, output, adapter)
        ids = list(item.token_ids)
        smoke_rows.append(dict(expected_ids=[token], ids=ids, cap=cap, expected_finish=expected,
                               engine_finish=item.finish_reason, engine_stop=item.stop_reason,
                               matched=ids == [token] and stop_classification(
                                   ids, cap, item.finish_reason, item.stop_reason) == expected))
    atomic(out / f"stop-smoke-{time.time_ns()}.json",
           dict(rows=smoke_rows, wall_seconds=time.monotonic() - smoke_started,
                manifest_sha256=manifest_id, runtime_sha256=runtime_id))
    if not all(row["matched"] for row in smoke_rows):
        raise ValueError("Raw stop/special-token smoke failed, no scoring chunks generated")

    for index, batch in pending:
        cap, temperature = DOMAIN[batch[0]["domain"]]
        prompts = [TokensPrompt(prompt_token_ids=r["prompt_token_ids"]) for r in batch]
        params = [SamplingParams(**SAMPLING, max_tokens=cap, temperature=temperature, seed=r["seed"],
                                 output_kind=RequestOutputKind.FINAL_ONLY) for r in batch]
        prev = preemptions(engine)
        with gpu_memory(handle, pynvml) as memory:
            before = time.monotonic()
            outputs = engine.generate(prompts, params, lora_request=lora, use_tqdm=False)
            elapsed = time.monotonic() - before
        after = preemptions(engine)
        if len(outputs) != len(batch):
            raise ValueError("Engine output count does not match chunk")
        rows = []
        for request, result in zip(batch, outputs):
            item = checked_completion(request, result, adapter)
            tokens = list(item.token_ids)
            rows.append(dict(request_id=request["request_id"], seed=request["seed"],
                             prompt_token_ids_sha256=request["prompt_token_ids_sha256"],
                             generated_token_ids=tokens, engine_request_id=result.request_id,
                             engine_finish_reason=item.finish_reason, engine_stop_reason=item.stop_reason,
                             finish_reason=stop_classification(tokens, cap, item.finish_reason, item.stop_reason)))
        content = dict(index=index, rows=rows, generation_seconds=elapsed, device_peak_bytes_sampled=max(memory, default=None),
                       nvml_interval_seconds=.1, preemptions=after - prev if prev is not None and after is not None else None,
                       manifest_sha256=manifest_id, runtime_sha256=runtime_id)
        atomic(chunk_path(out, index), {"content": content, "content_sha256": object_hash(content)})
        print(f"{batch[0]['domain']} chunk committed in {elapsed:.3f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
