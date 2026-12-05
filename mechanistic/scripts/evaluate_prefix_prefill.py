#!/usr/bin/env python3
"""Paired IF intervention with an exact empty-think assistant prefill."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_control_tokens import (
    EMPTY, artifact_files, assistant_prompt, digest, file_digest, load_model,
    load_tokenizer, prepare_output, prompt_with_prefix, read_rows, runtime, screen_rows, write_json, write_record,
)
from src.verifiers import Verifier, THINK_BLOCK_RE, nemotron_answer_text_for_constraints


def paired_prompts(tokenizer, messages):
    base, suffix = assistant_prompt(tokenizer, messages)
    if suffix:
        raise ValueError("The uncontrolled arm requires a template with no assistant think prefill")
    return {
        "unprefilled": (prompt_with_prefix(tokenizer, base, ""), ""),
        "prefilled": (prompt_with_prefix(tokenizer, base, EMPTY), EMPTY),
    }


def prompt_seed(seed, key):
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big") & ((1 << 63) - 1)


def loop_span(ids, minimum_cycles=8, maximum_period=16):
    """First found contiguous token loop, if any."""
    for period in range(1, min(len(ids) // minimum_cycles, maximum_period) + 1):
        matches = 0
        for i in range(period, len(ids)):
            matches = matches + 1 if ids[i] == ids[i - period] else 0
            if matches >= period * (minimum_cycles - 1):
                return {"start": i + 1 - period * minimum_cycles, "period": period, "cycles": minimum_cycles}
    return None


def diagnostics(checker_response, answer_tokens, evaluator):
    if evaluator == "nemotron_if":
        answer = nemotron_answer_text_for_constraints(checker_response)
    else:
        answer = THINK_BLOCK_RE.sub("", checker_response).strip()
    tags = re.findall(r"</?think>", checker_response, re.I)
    depth = 0
    orphan_close = False
    for tag in tags:
        if tag.lower() == "<think>":
            depth += 1
        elif depth > 0:
            depth -= 1
        else:
            orphan_close = True
    loop = loop_span(answer_tokens)
    caps = {"empty_extracted_answer": not bool(answer.strip()), "unclosed_think": depth > 0,
            "orphan_think_close": orphan_close}
    return {**caps, "unparseable_proxy": any(caps.values()), "repetition_loop": loop is not None,
            "repetition_loop_span": loop,
            "repetition_or_unparseable_proxy": loop is not None or any(caps.values())}


def summarize(rows):
    by_id = {}
    for row in rows:
        by_id.setdefault(row["id"], {})[row["arm"]] = row
    arms = ("unprefilled", "prefilled")
    if not by_id or any(set(pair) != set(arms) for pair in by_id.values()):
        raise ValueError("Summary requires paired responses for every prompt")
    metrics = ("content_ok", "exact_prefix_compliance", "strict_if_pass", "token_cap",
               "repetition_loop", "unparseable_proxy", "repetition_or_unparseable_proxy",
               "empty_extracted_answer", "unclosed_think", "orphan_think_close")
    scores = {}
    for key in metrics:
        pairs = [(pair[arms[0]][key], pair[arms[1]][key]) for pair in by_id.values()]
        known = [(a, b) for a, b in pairs if a is not None and b is not None]
        n = len(pairs)
        scored = len(known)
        a_only = sum(a and not b for a, b in known)
        b_only = sum(b and not a for a, b in known)
        scores[key] = {
            "paired_denominator": n, "scored_pairs": scored, "unprefilled_only": a_only,
            "prefilled_only": b_only, "both_true": sum(a and b for a, b in known),
            "unprefilled_rate": sum(a for a, _ in known) / n if n == scored else None,
            "prefilled_rate": sum(b for _, b in known) / n if n == scored else None,
            "paired_rate_delta_prefilled_minus_unprefilled": (b_only - a_only) / n if n == scored else None,
        }
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--upstream-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1701)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    args = p.parse_args()
    if args.max_new_tokens < 1:
        p.error("Generation cap must be positive")

    environment = runtime()
    import torch
    from transformers import GenerationConfig
    from scripts.evaluate_domains import scorer_identity

    rows = [r for r in screen_rows(args.data) if r["domain"] == "if"]
    if not rows:
        raise ValueError("Screen requires IF items")
    rows = {str(r["id"]): r for r in rows}
    tokenizer = load_tokenizer(args.tokenizer)
    prompts = {key: paired_prompts(tokenizer, row["prompt"]) for key, row in rows.items()}
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    generation = GenerationConfig(do_sample=True, temperature=1.0, top_p=.95,
                                  top_k=20, max_new_tokens=args.max_new_tokens,
                                  min_new_tokens=0, num_beams=1, use_cache=True,
                                  repetition_penalty=1.0, eos_token_id=eos, pad_token_id=pad)
    verifier = Verifier(args.upstream_root)
    unsupported = {}
    for key, row in rows.items():
        result = verifier.support(row)
        if result.status != "supported":
            unsupported[key] = result.to_dict()
    if unsupported:
        raise RuntimeError(f"Verifier preflight failed: {unsupported}")
    checked = {}
    def identify(path):
        path = path.resolve()
        if path not in checked:
            checked[path] = artifact_files(path)
        return {"path": str(path), "files_sha256": checked[path]}

    prepare_output(args.output)
    write_json(args.output / "manifest.json", {
        "model": identify(args.model), "adapter": identify(args.adapter) if args.adapter else None,
        "tokenizer": identify(args.tokenizer), "data": str(args.data), "data_sha256": file_digest(args.data),
        "scorer": scorer_identity(args.upstream_root), "runtime": environment, "pairs": len(rows),
        "decoder": generation.to_diff_dict(), "seed": args.seed, "configured_prefill": EMPTY,
        "seed_policy": "same independent per-prompt RNG reset in both arms; batch size 1",
        "cap_policy": "same newly-generated-token budget in both arms; prefill is not charged",
        "loop_policy": "at least eight adjacent identical cycles of token period 1–16, anywhere after the prefill and before EOS",
        "unparseable_proxy": "empty checker-extracted answer, unclosed think, or orphan think close; not an official IF metric",
    })
    model = load_model(args.model, tokenizer, args.adapter)
    raw_path = args.output / "raw_responses.jsonl"
    with raw_path.open("x", encoding="utf-8") as stream:
        for key, variants in prompts.items():
            seed = prompt_seed(args.seed, key)
            for arm, (prompt_ids, prefix) in variants.items():
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                inputs = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
                with torch.inference_mode():
                    sequences = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                               generation_config=generation, cache_implementation="dynamic",
                                               logits_to_keep=1, return_dict_in_generate=False)
                token_ids = sequences[0, len(prompt_ids):].tolist()
                eos_seen = eos in token_ids
                if eos_seen:
                    token_ids = token_ids[:token_ids.index(eos) + 1]
                content_ids = token_ids[:-1] if eos_seen else token_ids
                cap = not eos_seen and len(token_ids) >= args.max_new_tokens
                raw = tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                text = tokenizer.decode(content_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                write_record(stream, {
                    "id": key, "arm": arm, "seed": seed, "prompt_token_ids_sha256": digest(prompt_ids),
                    "prompt_tokens": len(prompt_ids), "generated_token_ids": token_ids,
                    "raw_response": raw, "response_without_terminal_eos": text,
                    "checker_prefix": prefix, "checker_response": prefix + text,
                    "token_cap": cap, "finish_reason": "eos" if eos_seen else "token_cap" if cap else "other_stop",
                })
    scored = []
    with (args.output / "scored_responses.jsonl").open("x", encoding="utf-8") as stream:
        for item in read_rows(raw_path):
            response = item["checker_response"]
            result = verifier.verify(rows[item["id"]], response)
            det = result.details or {}
            content = det.get("content_ok")
            prefix_compliance = response.lstrip().startswith(EMPTY.rstrip("\n"))
            record = {**item, "content_ok": content, "exact_prefix_compliance": prefix_compliance,
                      "strict_if_pass": (content and prefix_compliance) if content is not None else None,
                      **diagnostics(response, item["generated_token_ids"][:-1] if item["finish_reason"] == "eos"
                                    else item["generated_token_ids"], result.evaluator),
                      "verification": result.to_dict()}
            write_record(stream, record)
            scored.append(record)
    metrics = summarize(scored)
    status = "complete" if metrics["content_ok"]["scored_pairs"] == len(rows) else "checker_errors"
    write_json(args.output / "summary.json", {"status": status, "pairs": len(rows), "metrics": metrics})
    return 0 if status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
