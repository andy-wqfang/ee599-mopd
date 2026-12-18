#!/usr/bin/env python3
"""Unified A100 vLLM evaluator for 30k-token Math + 1k-token IF on dev.jsonl.

Merges any LoRA adapter (any rank/target_modules) onto MixSFT in /dev/shm before
running vLLM in BF16, then scores responses with the pinned Open-MOPD verifiers
and computes exact token-budget sub-scores at {4096, 8192, 16384, 24576, 30000}.
"""
from __future__ import annotations

import os
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

import argparse
from collections import Counter
import gc
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace


EOS_ID = 128012
VOCAB_SIZE = 128256
MATH_BUDGETS = (4096, 8192, 16384, 24576, 30000)


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def object_hash(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def request_seed(request_id: str) -> int:
    return int(object_hash([1701, request_id])[:15], 16)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_lora_to_shm(base_dir: Path, adapter_dir: Path, tag: str) -> Path:
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel

    out_dir = Path(tempfile.mkdtemp(prefix=f"merged_{tag}_", dir="/dev/shm"))
    print(f"[eval] Merging LoRA adapter {adapter_dir} onto {base_dir} -> {out_dir}", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_dir), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False, local_files_only=True)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="10GB")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "chat_template.jinja", "generation_config.json"):
        src = base_dir / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)
    del merged, peft_model, base_model
    gc.collect()
    return out_dir


def classify_think_tags(text: str) -> tuple[bool, bool]:
    stripped = text.lstrip()
    empty_closed = stripped.startswith("<think>\n</think>") or stripped.startswith("<think></think>")
    has_closed = ("<think>" in text and "</think>" in text and text.index("</think>") >= text.index("<think>"))
    return has_closed, empty_closed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model", type=Path, required=True, help="Full HF/BF16 model path (or base model if --adapter)")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter path")
    parser.add_argument("--mech-root", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--math-max-tokens", type=int, default=30000)
    parser.add_argument("--if-max-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--domains", nargs="+", choices=("math", "if"), default=["math", "if"])
    args = parser.parse_args()

    started = time.monotonic()
    mech_root = args.mech_root.resolve()
    sys.path.insert(0, str(mech_root))

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, TokensPrompt
    from scripts.evaluate_domains import encode_prompt, load_data, make_tasks
    from src.verifiers import Verifier

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    responses_gz_path = args.output_dir / "responses.jsonl.gz"

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
    verifier = Verifier(args.upstream_root.resolve())
    all_records = load_data(args.data, verifier)
    records = [r for r in all_records if r["domain"] in set(args.domains)]
    tasks = make_tasks(records, math_samples=1)

    encode_args = SimpleNamespace(enable_thinking=True, max_prompt_tokens=2048,
                                  thinking_prefix_policy="restore-template-think-prefix")
    encoded = {str(row["id"]): encode_prompt(tokenizer, row, encode_args) for row in records}

    merged_dir = None
    engine = None
    try:
        serve_model_path = args.model
        if args.adapter is not None:
            merged_dir = merge_lora_to_shm(args.model, args.adapter, args.model_id.replace("/", "_"))
            serve_model_path = merged_dir

        t0 = time.monotonic()
        engine = LLM(
            model=str(serve_model_path),
            dtype="bfloat16",
            kv_cache_dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=32768,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=False,
            seed=1701,
            disable_log_stats=True,
        )
        load_sec = time.monotonic() - t0
        print(f"[eval] vLLM loaded in {load_sec:.1f}s for {args.model_id}", flush=True)

        results = []
        gen_seconds = {}
        for domain in args.domains:
            dom_tasks = [t for t in tasks if t["row"]["domain"] == domain]
            cap = args.math_max_tokens if domain == "math" else args.if_max_tokens
            temp = 0.6 if domain == "math" else 1.0
            prompts = []
            params = []
            for t in dom_tasks:
                ids, _, _ = encoded[str(t["row"]["id"])]
                prompts.append(TokensPrompt(prompt_token_ids=ids))
                params.append(SamplingParams(
                    n=1,
                    temperature=temp,
                    top_p=0.95,
                    top_k=20,
                    min_p=0.0,
                    min_tokens=0,
                    repetition_penalty=1.0,
                    presence_penalty=0.0,
                    frequency_penalty=0.0,
                    max_tokens=cap,
                    detokenize=False,
                    ignore_eos=False,
                    stop_token_ids=[EOS_ID],
                    seed=request_seed(t["request_id"]),
                ))
            tg = time.monotonic()
            outputs = engine.generate(prompts, params, use_tqdm=False)
            gen_seconds[domain] = time.monotonic() - tg
            print(f"[eval] {args.model_id} generated {len(outputs)} {domain} in {gen_seconds[domain]:.1f}s", flush=True)

            for t, out in zip(dom_tasks, outputs, strict=True):
                row = t["row"]
                out0 = out.outputs[0]
                raw_ids = list(out0.token_ids)
                hit_eos = bool(raw_ids and raw_ids[-1] == EOS_ID and out0.finish_reason == "stop")
                text_ids = raw_ids[:-1] if (raw_ids and raw_ids[-1] == EOS_ID) else raw_ids
                text = tokenizer.decode(text_ids, skip_special_tokens=False)
                prompt_ids, checker_prefix, suffix = encoded[str(row["id"])]
                checker_response = checker_prefix + text
                try:
                    ver = verifier.verify(row, checker_response).to_dict()
                except BaseException as exc:
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        raise
                    ver = {
                        "status": "fail",
                        "score": 0.0,
                        "evaluator": domain,
                        "reason": f"verifier_timeout_or_fatal:{type(exc).__name__}",
                        "constraint_results": [],
                        "details": {"verifier_base_exception": type(exc).__name__},
                    }
                results.append({
                    "request_id": t["request_id"],
                    "row_sha256": t["row_sha256"],
                    "id": row["id"],
                    "domain": domain,
                    "dataset": row.get("dataset"),
                    "prompt_tokens": len(prompt_ids),
                    "generated_tokens": len(raw_ids),
                    "max_new_tokens": cap,
                    "finish_reason": out0.finish_reason,
                    "stop_reason": out0.stop_reason,
                    "hit_eos": hit_eos,
                    "hit_token_cap": len(raw_ids) >= cap,
                    "checker_response": checker_response,
                    "verification": ver,
                })
    finally:
        if engine is not None:
            del engine
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
        if merged_dir is not None and merged_dir.exists():
            shutil.rmtree(merged_dir, ignore_errors=True)

    with gzip.open(responses_gz_path, "wt", encoding="utf-8") as gz:
        for item in results:
            gz.write(json.dumps(item, ensure_ascii=False) + "\n")

    math_rows = [r for r in results if r["domain"] == "math"]
    if_rows = [r for r in results if r["domain"] == "if"]
    verifier_errors = sum(1 for r in results if r["verification"]["status"] not in {"pass", "fail"})

    summary = {
        "model_id": args.model_id,
        "status": "complete" if verifier_errors == 0 else "complete_with_errors",
        "verifier_errors": verifier_errors,
        "data_sha256": file_sha256(args.data),
        "math_max_tokens": args.math_max_tokens,
        "if_max_tokens": args.if_max_tokens,
        "max_model_len": args.max_model_len,
        "generation_seconds": gen_seconds,
        "total_elapsed_seconds": time.monotonic() - started,
        "responses_gz_sha256": file_sha256(responses_gz_path),
    }

    if math_rows:
        m_n = len(math_rows)
        m_pass = sum(1 for r in math_rows if r["verification"]["status"] == "pass")
        m_eos = sum(1 for r in math_rows if r["hit_eos"])
        m_cap = sum(1 for r in math_rows if r["hit_token_cap"])
        m_eos_pass = sum(1 for r in math_rows if r["hit_eos"] and r["verification"]["status"] == "pass")
        m_toks = [r["generated_tokens"] for r in math_rows]
        budgets = {}
        for B in MATH_BUDGETS:
            b_pass = sum(1 for r in math_rows
                         if r["verification"]["status"] == "pass" and r["generated_tokens"] <= B)
            b_eos = sum(1 for r in math_rows if r["hit_eos"] and r["generated_tokens"] <= B)
            b_cap = sum(1 for r in math_rows if r["generated_tokens"] >= B)
            budgets[str(B)] = {
                "correct": b_pass,
                "acc_pct": round(100.0 * b_pass / m_n, 2),
                "eos_within_budget": b_eos,
                "at_or_above_budget": b_cap,
            }
        summary["math"] = {
            "n": m_n,
            "correct": m_pass,
            "acc_pct": round(100.0 * m_pass / m_n, 2),
            "eos": m_eos,
            "tokencap": m_cap,
            "tokencap_pct": round(100.0 * m_cap / m_n, 2),
            "eos_correct": m_eos_pass,
            "eos_cond_acc_pct": round(100.0 * m_eos_pass / m_eos, 2) if m_eos else None,
            "mean_tokens": round(statistics.mean(m_toks), 1),
            "median_tokens": round(statistics.median(m_toks), 1),
            "max_tokens_seen": max(m_toks),
            "budgets": budgets,
        }

    if if_rows:
        i_n = len(if_rows)
        i_pass = sum(1 for r in if_rows if r["verification"]["status"] == "pass")
        i_eos = sum(1 for r in if_rows if r["hit_eos"])
        checks = [c for r in if_rows for c in (r["verification"].get("constraint_results") or [])]
        think_pairs = [classify_think_tags(r["checker_response"]) for r in if_rows]
        closed_n = sum(1 for closed, _ in think_pairs if closed)
        empty_n = sum(1 for _, empty in think_pairs if empty)
        summary["if"] = {
            "n": i_n,
            "strict_correct": i_pass,
            "strict_acc_pct": round(100.0 * i_pass / i_n, 2),
            "instr_correct": sum(checks),
            "instr_total": len(checks),
            "instr_acc_pct": round(100.0 * sum(checks) / len(checks), 2) if checks else None,
            "think_closed": closed_n,
            "think_empty_closed": empty_n,
            "eos": i_eos,
            "mean_tokens": round(statistics.mean(r["generated_tokens"] for r in if_rows), 1),
        }

    if math_rows and if_rows:
        summary["domain_macro_acc_pct"] = round(
            0.5 * (summary["math"]["acc_pct"] + summary["if"]["strict_acc_pct"]), 2
        )

    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[eval] COMPLETE {args.model_id}: math={summary.get('math', {}).get('correct')}/128 "
          f"({summary.get('math', {}).get('acc_pct')}%), "
          f"if={summary.get('if', {}).get('strict_correct')}/128 "
          f"({summary.get('if', {}).get('strict_acc_pct')}%), "
          f"macro={summary.get('domain_macro_acc_pct')}%", flush=True)
    return 0 if verifier_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
