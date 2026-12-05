#!/usr/bin/env python3
"""Compare HF/PEFT and native-vLLM LoRA next-token effects on fixed dev contexts."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

if __package__:
    from . import vllm_dev_timing as helpers, vllm_token_worker as raw, vllm_token_worker_3090 as local
    from . import vllm_lora_sanity_worker as native_worker
    from . import vllm_stage3_contract as contract
else:
    import vllm_dev_timing as helpers
    import vllm_token_worker as raw
    import vllm_token_worker_3090 as local
    import vllm_lora_sanity_worker as native_worker
    import vllm_stage3_contract as contract

hf = helpers.hf
PURPOSE = "mopd-fixed-dev-native-lora-numeric-check-v1"
K = 32
THRESHOLD = .01
CONTEXT_SUFFIXES = ("", "<think>\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(args):
    from transformers import AutoTokenizer
    require(hf.file_hash(helpers.DATA) == raw.PILOT_SHA, "Fixed dev roster changed")
    rows = [json.loads(line) for line in helpers.DATA.read_text().splitlines()]
    snapshot = {"model": contract.load_snapshot(args.model), "adapter": contract.load_snapshot(args.adapter)}
    base = helpers.check_model(args.model)
    adapter = helpers.check_adapter(args.adapter, args.adapter_expected_base, args.adapter_base_sha256,
                                    hf.object_hash(base["files"]))
    contract.validate_checkpoint_layout(base, "full")
    contract.validate_checkpoint_layout(adapter, "lora")
    contract.verify_load_snapshot({"model": base, "adapter": adapter}, snapshot)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    require(tokenizer.eos_token_id == raw.EOS and tokenizer.chat_template, "Unexpected tokenizer or EOS")
    cases = [r for r in rows if r["domain"] == "math"] + [r for r in rows if r["domain"] == "if"][::4]
    contexts = []
    for row in cases:
        ids, _, _ = hf.encode_prompt(tokenizer, row, SimpleNamespace(enable_thinking=True, max_prompt_tokens=2048,
                                     thinking_prefix_policy="restore-template-think-prefix"))
        for suffix in CONTEXT_SUFFIXES:
            tokens = ids + tokenizer.encode(suffix, add_special_tokens=False)
            raw.check_ids(tokens, 2048)
            contexts.append(dict(context_id=hf.object_hash([row["id"], suffix]), row_id=row["id"], domain=row["domain"],
                                 suffix=suffix, prompt_token_ids=tokens, prompt_token_ids_sha256=hf.object_hash(tokens)))
    require(len(contexts) == 24, "Unexpected fixed context count")
    return dict(purpose=PURPOSE, data_sha256=raw.PILOT_SHA, top_k=K, contexts=contexts, base=base, adapter=adapter,
                adapter_expected_base=args.adapter_expected_base, artifact_load_snapshot=snapshot,
                tokenizer=hf.tokenizer_identity(args.model), tokenizer_vocab_sha256=hf.object_hash(tokenizer.get_vocab()),
                chat_template_sha256=hf.object_hash(tokenizer.chat_template),
                engine=contract.engine_for(args.engine_profile),
                sources={"driver": hf.file_hash(__file__), "native_worker": hf.file_hash(native_worker.__file__),
                         "hf_encoding": hf.file_hash(hf.__file__), "runtime_helpers": hf.file_hash(local.__file__),
                         "graph_replay": hf.file_hash(contract.graph.__file__),
                         "graph_r2_reference": hf.file_hash(contract.graph.reference.__file__)})


def matched_decode_contexts(plan, native):
    """Only subtract graph scores evaluated after the identical first token."""
    require(native["plan_sha256"] == hf.object_hash(plan), "Native decode plan changed")
    contract.graph.check_startup(native["graph_startup"])
    result, excluded = [], []
    for role in ("base", "adapter"):
        require([r["context_id"] for r in native["graph_decode"][role]] ==
                [r["context_id"] for r in plan["contexts"]], "Missing/reordered graph decode proof")
    for i, context in enumerate(plan["contexts"]):
        base, adapter = [native["graph_decode"][mode][i] for mode in ("base", "adapter")]
        for role, row in zip(("base", "adapter"), (base, adapter), strict=True):
            contract.graph.check_replay(row["graph_proof"], single_decode=True)
            require(row["first_token"] == native["scores"][role][i]["greedy_token"], "Graph decode prefix differs from native prefill")
        if base["first_token"] == adapter["first_token"]:
            ids = context["prompt_token_ids"] + [base["first_token"]]
            raw.check_ids(ids, 2048)
            result.append(dict(context, prompt_token_ids=ids, first_token=base["first_token"]))
        else:
            excluded.append(context["context_id"])
    require(result, "No shared native first-token prefix for graph comparison")
    return result, excluded


def hf_scores(output):
    import importlib.metadata
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    plan = raw.read(output / "plan.json")
    require(plan["purpose"] == PURPOSE and plan["sources"]["driver"] == hf.file_hash(__file__)
            and plan["data_sha256"] == raw.PILOT_SHA, "Invalid fixed-dev parity plan")
    require(torch.cuda.device_count() == 1 and "RTX 3090" in torch.cuda.get_device_name(), "Expected one RTX 3090")
    pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
    require(all(line.strip() == str(os.getpid()) for line in pids.splitlines() if line.strip()),
            "RTX 3090 has another active compute process")
    decode_contexts = (matched_decode_contexts(plan, raw.read(output / "native.json"))[0]
                       if plan["engine"]["profile"] == contract.GRAPH_PROFILE else [])
    artifacts = {"model": plan["base"], "adapter": plan["adapter"]}
    contract.verify_load_snapshot(artifacts, plan["artifact_load_snapshot"])
    base = AutoModelForCausalLM.from_pretrained(plan["base"]["path"], local_files_only=True, trust_remote_code=False,
                 dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True).to("cuda")
    tuned = PeftModel.from_pretrained(base, plan["adapter"]["path"], is_trainable=False, local_files_only=True)
    contract.verify_load_snapshot(artifacts, plan["artifact_load_snapshot"])
    tuned.eval()
    adapter_params = [p for name, p in tuned.named_parameters() if "lora_" in name]
    require(bool(adapter_params), "HF adapter weights missing")
    scores, decode_scores, adapter_dtypes = {}, {}, {}
    with torch.inference_mode():
        for mode, dtype in (("base", None), ("adapter_fp32", torch.float32), ("adapter_bf16", torch.bfloat16)):
            scores[mode] = []
            decode_scores[mode] = []
            if dtype is not None:
                for parameter in adapter_params:
                    parameter.data = parameter.data.to(dtype=dtype)
                require(all(p.dtype == dtype for p in adapter_params), "Failed to set HF adapter dtype")
                adapter_dtypes[mode] = str(dtype)
            with tuned.disable_adapter() if dtype is None else nullcontext():
                for req, result in [(r, scores[mode]) for r in plan["contexts"]] + [
                        (r, decode_scores[mode]) for r in decode_contexts]:
                    ids = torch.tensor([req["prompt_token_ids"]], dtype=torch.long, device="cuda")
                    mask = torch.ones_like(ids)
                    logits = tuned(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    ranks = logits.log_softmax(-1).topk(plan["top_k"])
                    top = [[int(t), float(v)] for t, v in zip(ranks.indices.tolist(), ranks.values.tolist(), strict=True)]
                    require(all(math.isfinite(v) for _, v in top), "Non-finite HF log probabilities")
                    result.append(dict(context_id=req["context_id"], top=top, greedy_token=top[0][0]))
    raw.atomic(output / "hf.json", dict(plan_sha256=hf.object_hash(plan), scores=scores,
          graph_decode=decode_scores if decode_contexts else None,
          runtime={"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
                   "versions": {p: importlib.metadata.version(p) for p in ("transformers", "peft")},
                   "adapter_execution_dtypes": adapter_dtypes, "base_dtype": "torch.bfloat16",
                   "logprobs_mode": "float32_log_softmax_on_raw_logits"}))


def compare(plan, hf_results, native_results):
    observed = (hf_results, native_results)
    contexts = [r["context_id"] for r in plan["contexts"]]
    require(all(r["plan_sha256"] == hf.object_hash(plan) for r in observed), "Different fixed-dev context plan")
    for r, modes in ((hf_results, ("base", "adapter_fp32", "adapter_bf16")), (native_results, ("base", "adapter"))):
        for k in modes:
            require([item["context_id"] for item in r["scores"][k]] == contexts, "Missing, duplicated or reordered context")
    rows = []
    for i, ctx in enumerate(plan["contexts"]):
        hb, ha, fp, vb, va = (data["scores"][mode][i] for data, mode in ((hf_results, "base"),
            (hf_results, "adapter_bf16"), (hf_results, "adapter_fp32"), (native_results, "base"), (native_results, "adapter")))
        maps = [dict(item["top"]) for item in (hb, ha, vb, va, fp)]
        require(all(len(m) == plan["top_k"] and all(type(t) is int and 0 <= t < raw.VOCAB and
                type(v) in (int, float) and math.isfinite(v) for t, v in m.items()) for m in maps), "Bad score table")
        ah, vh = maps[0].keys() & maps[1].keys(), maps[2].keys() & maps[3].keys()
        common = ah & vh
        hd = {t: maps[1][t] - maps[0][t] for t in common}
        vd = {t: maps[3][t] - maps[2][t] for t in common}
        directional = [t for t in common if abs(hd[t]) >= THRESHOLD and abs(vd[t]) >= THRESHOLD]
        hmax = max((abs(maps[1][t] - maps[0][t]) for t in ah), default=0)
        vmax = max((abs(maps[3][t] - maps[2][t]) for t in vh), default=0)
        cast_shared = maps[1].keys() & maps[4].keys()
        fp_shared = maps[0].keys() & maps[4].keys()
        fp32_effect = max((abs(maps[4][t] - maps[0][t]) for t in fp_shared), default=0)
        rows.append(dict(context_id=ctx["context_id"], domain=ctx["domain"],
                         baseline_top_token_match=hb["greedy_token"] == vb["greedy_token"],
                         adapted_top_token_match=ha["greedy_token"] == va["greedy_token"],
                         native_vs_hf_fp32_top_token_match=fp["greedy_token"] == va["greedy_token"],
                         hf_fp32_vs_bf16_top_token_match=fp["greedy_token"] == ha["greedy_token"],
                         hf_top_token_changed=hb["greedy_token"] != ha["greedy_token"],
                         native_top_token_changed=vb["greedy_token"] != va["greedy_token"],
                         hf_max_shared_logprob_shift=hmax, native_max_shared_logprob_shift=vmax,
                         hf_fp32_max_shared_logprob_shift=fp32_effect,
                         hf_cast_shared_token_count=len(cast_shared),
                         hf_cast_logprob_mae=statistics.mean(abs(maps[1][t] - maps[4][t]) for t in cast_shared) if cast_shared else None,
                         shared_token_count=len(common), delta_pairs_above_threshold=len(directional),
                         same_sign=sum(hd[t] * vd[t] > 0 for t in directional),
                         delta_mae=statistics.mean(abs(hd[t] - vd[t]) for t in common) if common else None))
    count = lambda k: sum(row[k] for row in rows)
    return dict(rows=rows, contexts=len(rows), effect_threshold_nats=THRESHOLD,
                hf_effect_contexts=sum(row["hf_max_shared_logprob_shift"] >= THRESHOLD or row["hf_top_token_changed"] for row in rows),
                native_effect_contexts=sum(row["native_max_shared_logprob_shift"] >= THRESHOLD or row["native_top_token_changed"] for row in rows),
                baseline_top_token_matches=count("baseline_top_token_match"),
                adapted_top_token_matches=count("adapted_top_token_match"),
                native_vs_hf_fp32_top_token_matches=count("native_vs_hf_fp32_top_token_match"),
                hf_fp32_vs_bf16_top_token_matches=count("hf_fp32_vs_bf16_top_token_match"),
                delta_pair_count=count("delta_pairs_above_threshold"), delta_sign_matches=count("same_sign"),
                interpretation="HF FP32 vs HF BF16 isolates adapter casting; native BF16 vs HF BF16 compares engines. "
                               "The direction threshold is descriptive, not a numerical-parity claim.")


def compare_graph(plan, first, second):
    shared, excluded = matched_decode_contexts(plan, second)
    shared_ids = {row["context_id"] for row in shared}
    decode_plan = plan | {"contexts": shared}
    digest = hf.object_hash(decode_plan)
    native = {role: [r for r in rows if r["context_id"] in shared_ids] for role, rows in second["graph_decode"].items()}
    result = compare(decode_plan, {"plan_sha256": digest, "scores": first["graph_decode"]},
                     {"plan_sha256": digest, "scores": native})
    result.update(excluded_different_native_first_tokens=excluded, graph_startup=second["graph_startup"],
                  native_replay_verified_contexts=len(plan["contexts"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-worker", type=Path)
    for key in ("model", "adapter", "output", "vllm-python"):
        parser.add_argument("--" + key, type=Path)
    for key in ("adapter-expected-base", "adapter-base-sha256"):
        parser.add_argument("--" + key)
    parser.add_argument("--max-wall-seconds", type=float, default=900)
    parser.add_argument("--engine-profile", choices=contract.PROFILES, default=contract.PROFILE)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.hf_worker:
        hf_scores(args.hf_worker)
        return 0
    required = (args.model, args.adapter, args.output, args.adapter_expected_base, args.adapter_base_sha256)
    if not all(required) or not (args.prepare_only or args.vllm_python) or not 0 < args.max_wall_seconds < float("inf"):
        parser.error("Need model, adapter, expected base string and SHA, output, and isolated native interpreter")
    start = time.monotonic()
    plan = prepare(args)
    args.output.mkdir(parents=True, exist_ok=True)
    plan_file = args.output / "plan.json"
    with hf.output_lock(args.output):
        if plan_file.exists():
            require(raw.read(plan_file) == plan and not any((args.output / f).exists()
                    for f in ("hf.json", "native.json", "worker-failed.json", "summary.json")), "Use fresh probe output after a generation attempt")
        else:
            raw.atomic(plan_file, plan)
        if args.prepare_only:
            print(hf.object_hash(plan))
            return 0
        def run_hf():
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--hf-worker", str(args.output.resolve())],
                           check=True, timeout=max(1., start + args.max_wall_seconds - time.monotonic()),
                           env=os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})

        def run_native():
            previous = helpers.worker
            helpers.worker = native_worker
            try:
                helpers.run_worker(args, start + args.max_wall_seconds)
            finally:
                helpers.worker = previous

        is_graph = args.engine_profile == contract.GRAPH_PROFILE
        for branch in ((run_native, run_hf) if is_graph else (run_hf, run_native)):
            branch()
        first, second = (raw.read(args.output / (k + ".json")) for k in ("hf", "native"))
        summary = compare(plan, first, second)
        if is_graph:
            summary["graph_shared_prefix_decode"] = compare_graph(plan, first, second)
        raw.atomic(args.output / "summary.json", summary | {"plan_sha256": hf.object_hash(plan),
                    "hf_runtime": first["runtime"], "native_runtime": second["runtime"]})
        print(hf.canonical({k: v for k, v in summary.items() if k != "rows"}))
        primary = summary["graph_shared_prefix_decode"] if is_graph else summary
        return 0 if primary["hf_effect_contexts"] and primary["native_effect_contexts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
