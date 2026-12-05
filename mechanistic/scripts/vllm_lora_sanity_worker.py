#!/usr/bin/env python3
"""Isolated vLLM next-token scores for the fixed development LoRA sanity probe."""
import argparse
import math
import os
from pathlib import Path
import sys

if __package__:
    from . import vllm_token_worker as raw, vllm_token_worker_3090 as local
    from . import vllm_stage3_contract as contract
else:
    import vllm_token_worker as raw
    import vllm_token_worker_3090 as local
    import vllm_stage3_contract as contract

atomic = raw.atomic


def run(directory):
    plan = raw.read(directory / "plan.json")
    if plan["engine"]["profile"] == contract.GRAPH_PROFILE:
        contract.graph.enable_environment()
        contract.graph.reference.disk_guard(directory)
        with contract.graph.Recorder() as recorder:
            return score(directory, plan, recorder)
    return score(directory, plan, None)


def score(directory, plan, recorder):
    import pynvml
    import torch
    import vllm
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import RequestOutputKind

    if (plan["purpose"] != "mopd-fixed-dev-native-lora-numeric-check-v1" or plan["data_sha256"] != raw.PILOT_SHA
        or plan["sources"]["native_worker"] != raw.file_hash(__file__)
        or plan["sources"]["graph_replay"] != raw.file_hash(contract.graph.__file__)
        or plan["sources"]["graph_r2_reference"] != raw.file_hash(contract.graph.reference.__file__)
        or plan["engine"] != contract.engine_for(plan["engine"]["profile"])
        or sys.prefix == sys.base_prefix or vllm.__version__ != local.VERSION
        or torch.__version__ != local.TORCH_VERSION or torch.version.cuda != "13.0"):
        raise ValueError("Not the pinned development LoRA sanity runtime/plan")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("Expected one visible Ampere RTX 3090")
    gpu = torch.cuda.get_device_properties(0)
    if "RTX 3090" not in gpu.name:
        raise RuntimeError(f"Unexpected GPU: {gpu.name}")
    pynvml.nvmlInit()
    if pynvml.nvmlDeviceGetCount() != 1:
        raise RuntimeError("Expected one physical RTX 3090")
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    if any(p.pid != os.getpid() for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)):
        raise RuntimeError("RTX 3090 has another active compute process")

    artifacts = {"model": plan["base"], "adapter": plan["adapter"]}
    contract.verify_load_snapshot(artifacts, plan["artifact_load_snapshot"])
    model = LLM(model=plan["base"]["path"], **plan["engine"]["settings"], enable_lora=True, max_loras=1,
                max_lora_rank=16, lora_dtype="bfloat16", logprobs_mode="raw_logprobs", max_logprobs=plan["top_k"])
    local.verify_resolved_settings(model, model.llm_engine.vllm_config, torch)
    contract.verify_load_snapshot(artifacts, plan["artifact_load_snapshot"])
    startup = recorder.startup(model.llm_engine.vllm_config) if recorder else None
    if model.model_config.dtype != torch.bfloat16 or model.model_config.logprobs_mode != "raw_logprobs":
        raise RuntimeError("Unexpected model dtype or logprob mode")
    lora = LoRARequest("sanity", 1, plan["adapter"]["path"])
    prompts = [TokensPrompt(prompt_token_ids=r["prompt_token_ids"]) for r in plan["contexts"]]
    steps = 2 if recorder else 1
    params = SamplingParams(temperature=0, max_tokens=steps, ignore_eos=bool(recorder),
                            logprobs=plan["top_k"], detokenize=False,
                            output_kind=RequestOutputKind.FINAL_ONLY, seed=1701)
    rows, decode = {}, {}

    def ranked(req, item, step):
        top = sorted(item.logprobs[step].items(), key=lambda pair: (-pair[1].logprob, pair[0]))[:plan["top_k"]]
        if len(top) != plan["top_k"] or any(not math.isfinite(v.logprob) for _, v in top):
            raise ValueError("Invalid native top-token scores")
        return dict(context_id=req["context_id"], top=[[int(t), float(v.logprob)] for t, v in top],
                    greedy_token=int(item.token_ids[step]))

    for kind, adapter in (("base", None), ("adapter", lora)):
        if recorder:
            # Exactly one decode per single request. A width-one FULL replay
            # is then proof for this exact second-position logprob vector.
            scored = []
            for prompt in prompts:
                recorder.reset()
                output, = model.generate([prompt], params, lora_request=adapter, use_tqdm=False)
                scored.append((output, recorder.proof(single_decode=True)))
        else:
            scored = [(item, None) for item in model.generate(prompts, params, lora_request=adapter, use_tqdm=False)]
        if len(scored) != len(prompts):
            raise ValueError("Missing next-token outputs")
        rows[kind] = []
        decode[kind] = []
        for req, (sample, proof) in zip(plan["contexts"], scored, strict=True):
            item = raw.checked_completion(req, sample, adapter)
            if not adapter and sample.lora_request:
                raise ValueError("Adapter unexpected on baseline request")
            if len(item.token_ids) != steps or item.logprobs is None or len(item.logprobs) != steps:
                raise ValueError("Unexpected greedy token or log probability count")
            rows[kind].append(ranked(req, item, 0))
            if recorder:
                decode[kind].append(dict(ranked(req, item, 1), first_token=rows[kind][-1]["greedy_token"], graph_proof=proof))
        contract.verify_load_snapshot(artifacts, plan["artifact_load_snapshot"])
    atomic(directory / "native.json", dict(plan_sha256=raw.object_hash(plan), scores=rows,
           graph_startup=startup, graph_decode=decode if recorder else None,
           runtime={"gpu": gpu.name, "torch": torch.__version__, "cuda": torch.version.cuda,
                    "vllm": vllm.__version__, "adapter_execution_dtype": "bfloat16",
                    "logprobs_mode": "raw_logprobs", "driver": str(pynvml.nvmlSystemGetDriverVersion()),
                    "installer_receipt_sha256": raw.file_hash(Path(sys.prefix) / "install-receipt.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
