#!/usr/bin/env python3
"""Frozen position-2 and replayed unclosed-think next-token probes."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re

OPEN = "<think>\n"
EMPTY = "<think>\n</think>\n"
CONTROLS = {"</think>": 128003, "Okay": 33413, "<|im_end|>": 128012}
ASSISTANT_HEADER = "<|im_start|>assistant\n"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write_record(stream, record):
    stream.write(canonical(record) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        write_record(stream, value)


def prepare_output(path):
    """Allow the controller to reserve a fresh run without allowing stale data."""
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {path}")
    unexpected = sorted(p.name for p in path.iterdir()
                        if p.name != "control" or p.is_symlink() or not p.is_dir())
    if unexpected:
        raise FileExistsError(f"Refusing non-fresh output directory {path}: {unexpected}")


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def validate_tokenizer(tokenizer):
    for text, expected in {OPEN: [128002, 198], EMPTY: [128002, 198, 128003, 198],
                           **{k: [v] for k, v in CONTROLS.items()}}.items():
        if encode(tokenizer, text) != expected:
            raise ValueError(f"Unexpected canonical tokenization for {text!r}")
    if tokenizer.eos_token_id != CONTROLS["<|im_end|>"]:
        raise ValueError("Unexpected student EOS ID")


def assistant_prompt(tokenizer, messages):
    kwargs = {"tokenize": False, "enable_thinking": True}
    without = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
    rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
    if not rendered.startswith(without + ASSISTANT_HEADER):
        raise ValueError("Unsupported generation template: cannot isolate the assistant suffix")
    base = without + ASSISTANT_HEADER
    suffix = rendered[len(base):]
    if suffix not in ("", OPEN, EMPTY):
        raise ValueError(f"Unexpected template-supplied assistant prefix: {suffix!r}")
    return base, suffix


def prompt_with_prefix(tokenizer, base, prefix):
    base_ids = encode(tokenizer, base)
    suffix_ids = encode(tokenizer, prefix)
    if encode(tokenizer, base + prefix) != base_ids + suffix_ids:
        raise ValueError("Unexpected tokenizer merge at the assistant-prefix boundary")
    return base_ids + suffix_ids


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def screen_rows(path):
    rows = list(read_rows(path))
    if not rows or len({str(r["id"]) for r in rows}) != len(rows):
        raise ValueError("Nonempty screen with unique prompt IDs required")
    if any(r["domain"] not in {"if", "math"} for r in rows):
        raise ValueError("Unexpected screen domain")
    return rows


def artifact_files(path):
    # Model directories can be unregistered restored checkpoints or HF snapshots.
    patterns = ("config.json", "generation_config.json", "model*.safetensors",
                "model*.safetensors.index.json", "pytorch_model*.bin",
                "pytorch_model*.bin.index.json", "adapter*.json", "adapter*.safetensors",
                "tokenizer*", "special_tokens_map.json", "chat_template*")
    files = sorted({p for pattern in patterns for p in path.glob(pattern) if p.is_file()})
    if not files:
        raise ValueError(f"No checkpoint/tokenizer assets in {path}")
    return {p.name: file_digest(p) for p in files}


def runtime():
    import torch
    import transformers
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA-visible BF16-capable accelerator is required")
    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "hip": torch.version.hip}


def load_tokenizer(path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    validate_tokenizer(tokenizer)
    return tokenizer


def load_model(path, tokenizer, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    native = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if native.get_vocab() != tokenizer.get_vocab() or native.special_tokens_map != tokenizer.special_tokens_map:
        raise ValueError(f"Model vocabulary incompatible with student tokenizer: {path}")
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        low_cpu_mem_usage=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
    return model.requires_grad_(False).eval().to("cuda")


def full_logps(logits):
    return logits.float().log_softmax(dim=-1)


def next_logps(model, ids, score_indices):
    import torch
    # SmolLM3 accepts an index tensor in logits_to_keep. Score the selected
    # causal output rows only, not [all prefix positions, entire vocabulary].
    inputs = torch.tensor([ids], dtype=torch.long, device=model.get_input_embeddings().weight.device)
    keep = torch.tensor(score_indices, dtype=torch.long, device=inputs.device)
    with torch.inference_mode():
        logits = model(input_ids=inputs, use_cache=False, logits_to_keep=keep).logits
        if logits.shape[:2] != (1, len(score_indices)):
            raise RuntimeError("Model did not honor sparse causal-logit row selection")
        return full_logps(logits[0]).cpu()


def describe(logps, tokenizer):
    import torch
    probs = logps.exp()
    top_lp, top_ids = logps.topk(5)
    return {
        "logp": {s: float(logps[i]) for s, i in CONTROLS.items()},
        "entropy_nats": float(-torch.special.xlogy(probs, probs).sum())
        if not torch.isfinite(logps).all() else float(-(probs * logps).sum()),
        "top5": [{"token_id": i, "token": tokenizer.convert_ids_to_tokens(i),
                  "decoded": tokenizer.decode([i], skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False),
                  "logp": lp}
                 for lp, i in zip(top_lp.tolist(), top_ids.tolist(), strict=True)],
    }


def teacher_kl(teacher, student, k=16):
    """Both directions are deliberately not conflated: KL(teacher || student)."""
    import torch
    if teacher.shape != student.shape:
        raise ValueError("Teacher and student logits have different vocabulary sizes")
    weights = teacher.exp()
    full = torch.where(weights > 0, weights * (teacher - student), 0).sum()
    t, ids = teacher.topk(k)
    s = student[ids]
    q, p = t.log_softmax(0), s.log_softmax(0)
    candidate = (q.exp() * (q - p)).sum()
    return {"full_vocab_kl_teacher_to_target_nats": float(full),
            "teacher_top16_renormalized_kl_nats": float(candidate),
            "teacher_top16_ids": ids.tolist(),
            "teacher_top16_teacher_mass": float(t.exp().sum()),
            "teacher_top16_target_mass": float(s.exp().sum())}


def ood_positions(end, count):
    """Offsets are observed tokens, including a terminal EOS if present."""
    if end < 3 or count < 2:
        raise ValueError("Need a nonempty trace and at least two position samples")
    n = min(end - 2, count)
    if n == 1:
        return [2]
    return [2 + (end - 3) * i // (n - 1) for i in range(n)]


def replay_rows(path, tokenizer, screen, max_rows, n_positions, seed):
    inputs = {str(r["id"]): r for r in screen if r["domain"] == "if"}
    latest = {}
    for row in read_rows(path):
        key = str(row["id"])
        if row["domain"] != "if" or row.get("request_status") != "resolved":
            continue
        if key in latest:
            raise ValueError(f"Ambiguous archived resolved response for {key}")
        latest[key] = row
    selected = []
    for key, row in sorted(latest.items()):
        if key not in inputs or inputs[key]["prompt"] != row["prompt"]:
            raise ValueError(f"Archived IF prompt does not match screen: {key}")
        checker = row["checker_response"]
        if not checker.startswith(OPEN) or re.search(r"</think>", checker, re.I):
            continue
        ids = row["generated_token_ids"]
        if len(ids) < 3 or ids[:2] != encode(tokenizer, OPEN) or 128003 in ids:
            raise ValueError(f"Archived unclosed-think text does not match token IDs: {key}")
        base, suffix = assistant_prompt(tokenizer, row["prompt"])
        if suffix or row.get("checker_prefix"):
            raise ValueError(f"Archived replay expected no template-provided think tokens: {key}")
        prompt_ids = prompt_with_prefix(tokenizer, base, "")
        if digest(prompt_ids) != row["prompt_token_ids_sha256"] or len(prompt_ids) != row["prompt_tokens"]:
            raise ValueError(f"Archived prompt token IDs do not match student tokenizer: {key}")
        original = tokenizer.decode(ids, skip_special_tokens=False)
        if original != row["raw_response"]:
            raise ValueError(f"Archived generated IDs do not decode to archived response: {key}")
        selected.append((row, prompt_ids, ids, ood_positions(len(ids), n_positions)))
    if not selected:
        raise ValueError("No eligible archived unclosed-think IF responses")
    rng = random.Random(seed)
    sample = rng.sample(selected, min(max_rows, len(selected)))
    return len(selected), sorted(sample, key=lambda item: str(item[0]["id"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", nargs=2, metavar=("NAME", "DIR"), required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--reference", action="append", nargs=2, metavar=("NAME", "DIR"), default=[])
    p.add_argument("--ood-responses", type=Path)
    p.add_argument("--ood-max-responses", type=int, default=16)
    p.add_argument("--ood-positions-per-response", type=int, default=16)
    p.add_argument("--seed", type=int, default=1701)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.ood_max_responses < 1 or args.ood_positions_per_response < 2:
        p.error("Require positive OOD response count and at least two position samples")
    name, model_path = args.model[0], Path(args.model[1])
    ref_paths = {name: Path(path) for name, path in args.reference}
    if len(ref_paths) != len(args.reference):
        p.error("Reference labels must be unique")
    environment = runtime()
    import torch
    tokenizer = load_tokenizer(args.tokenizer)
    rows = screen_rows(args.data)
    prompts = [prompt_with_prefix(tokenizer, assistant_prompt(tokenizer, row["prompt"])[0], OPEN)
               for row in rows]
    eligible, replay = replay_rows(args.ood_responses, tokenizer, rows, args.ood_max_responses,
                                   args.ood_positions_per_response, args.seed) if args.ood_responses else (0, [])
    artifacts = {}
    def identify(path):
        path = path.resolve()
        if path not in artifacts:
            artifacts[path] = artifact_files(path)
        return {"path": str(path), "files_sha256": artifacts[path]}
    prepare_output(args.output)
    write_json(args.output / "manifest.json", {
        "model": name, "model_artifact": identify(model_path),
        "adapter": identify(args.adapter) if args.adapter else None,
        "tokenizer": identify(args.tokenizer),
        "references": {n: identify(p) for n, p in ref_paths.items()},
        "data_sha256": file_digest(args.data), "data": str(args.data), "prompt_count": len(rows),
        "runtime": environment, "think_prefix": OPEN, "control_ids": CONTROLS,
        "ood": {"path": str(args.ood_responses) if args.ood_responses else None,
                "sha256": file_digest(args.ood_responses) if args.ood_responses else None,
                "seed": args.seed, "eligible": eligible, "selected_ids": [r["id"] for r, *_ in replay],
                "requested_positions_per_response": args.ood_positions_per_response},
        "causal_logit_policy": "BF16 model, FP32 log_softmax over entire model vocabulary",
        "kl_policy": "KL(reference||target), full vocabulary and separately renormalized on reference top-16",
    })
    refs = {}
    for ref_name, path in ref_paths.items():
        if path.resolve() == model_path.resolve() and not args.adapter:
            continue  # Use the target values directly for an identical reference.
        ref = load_model(path, tokenizer)
        refs[ref_name] = [next_logps(ref, ids, [len(ids) - 1])[0] for ids in prompts]
        del ref
        gc.collect()
        torch.cuda.empty_cache()
    model = load_model(model_path, tokenizer, args.adapter)
    with (args.output / "position2.jsonl").open("x", encoding="utf-8") as stream:
        for index, (row, ids) in enumerate(zip(rows, prompts, strict=True)):
            logps = next_logps(model, ids, [len(ids) - 1])[0]
            write_record(stream, {"model": name, "id": row["id"], "domain": row["domain"],
                                 "completion_position": 2, "prompt_ids_sha256": digest(ids),
                                 **describe(logps, tokenizer),
                                 "reference_kl": {ref_name: teacher_kl(refs[ref_name][index] if ref_name in refs else logps,
                                                                        logps)
                                                  for ref_name in ref_paths}})
    ood_count = 0
    if replay:
        with (args.output / "ood.jsonl").open("x", encoding="utf-8") as stream:
            for row, prompt_ids, observed, positions in replay:
                indices = [len(prompt_ids) + pos - 1 for pos in positions]
                all_logps = next_logps(model, prompt_ids + observed[:positions[-1]], indices)
                for pos, logps in zip(positions, all_logps, strict=True):
                    stats = describe(logps, tokenizer)
                    close, end = (stats["logp"][key] for key in ("</think>", "<|im_end|>"))
                    write_record(stream, {"model": name, "id": row["id"], "completion_position": pos,
                                         "archived_response_tokens": len(observed), "archived_finish_reason": row["finish_reason"],
                                         "observed_next_token_id": observed[pos], "observed_next_logp": float(logps[observed[pos]]),
                                         "logp_close_minus_logp_eos": close - end, **stats})
                    ood_count += 1
    write_json(args.output / "summary.json", {"position2_rows": len(rows), "ood_rows": ood_count,
                                              "ood_responses": len(replay), "status": "complete"})


if __name__ == "__main__":
    main()
