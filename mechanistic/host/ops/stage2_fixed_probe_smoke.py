"""Exercise padded diagnostic SDPA on real pinned BF16 models, without training."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path("/content/mopd-mechanistic")
CHILD = r'''
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

sys.path.insert(0, "scripts")
from train import resolve_config
from src.device import attention_backends, attention_context
from src.fixed_probe import FixedPosition2Probe, preserve_rng
from src.trainer import PromptSchedule, backbone, encode_prompt, teacher_mapping

start = time.monotonic()
config_path = Path("configs/stage2-a10040-cpu/pilot-full-C100-lr1e6-seed29-b2.json")
config = resolve_config(json.loads(config_path.read_text()))
tokenizer = AutoTokenizer.from_pretrained(config["models"]["student"], local_files_only=True)
schedule = PromptSchedule(Path(config["train_jsonl"]), config["seed"])
probe = FixedPosition2Probe.prepare(config, schedule, tokenizer, config["training"])
chosen = []
for domain in ("math", "if"):
    indices = sorted((i for i, row in enumerate(probe.rows) if row["domain"] == domain),
                     key=lambda i: len(probe.inputs[i]))
    chosen += [indices[0], indices[-1]]
probe.rows = [probe.rows[i] for i in chosen]
probe.inputs = [probe.inputs[i] for i in chosen]
if len({len(ids) for ids in probe.inputs[:2]}) != 2 or len({len(ids) for ids in probe.inputs[2:]}) != 2:
    raise RuntimeError("Smoke did not cover heterogeneous lengths")
mapping = teacher_mapping(config["arm"])
receipts = {}

def model_on_gpu(name):
    model = AutoModelForCausalLM.from_pretrained(
        config["models"][name], local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", low_cpu_mem_usage=True)
    return model.requires_grad_(False).eval().to("cuda")

def profile_forward(name, forward):
    tic = time.monotonic()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        result = forward()
        torch.cuda.synchronize()
    selected = sorted({evt.key for evt in prof.key_averages()
                       if evt.key.startswith("aten::_scaled_dot_product_")})
    if not selected:
        raise RuntimeError(f"No concrete SDPA kernel observed for {name}")
    receipts[name] = {"seconds": time.monotonic() - tic, "sdpa_ops": selected}
    print(json.dumps({"probe": name, **receipts[name]}), flush=True)
    return result

with preserve_rng(), attention_context(attention_backends(config["attention_backend"], generation=False)):
    if not torch.backends.cuda.flash_sdp_enabled() or torch.backends.cuda.math_sdp_enabled():
        raise RuntimeError("Smoke expected original Flash-only training context")
    for name in sorted(set(mapping.values())):
        model = model_on_gpu(name)
        profile_forward(name, lambda: probe.cache_teacher(model, name, mapping))
        if torch.backends.cuda.math_sdp_enabled() or torch.backends.cuda.mem_efficient_sdp_enabled():
            raise RuntimeError("Diagnostic fallback leaked into the outer training context")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    student = model_on_gpu("student")
    domains, rows = profile_forward("student_padded", lambda: probe.measure(student))
    with torch.inference_mode():
        ids = probe.inputs[0].unsqueeze(0).to("cuda")
        profile_forward("student_training_style_unpadded_no_grad",
                        lambda: backbone(student)(input_ids=ids, use_cache=False).last_hidden_state)
    # Do not reuse scientific dev prompts for the generation health check.
    synthetic = [
        {"id": "synthetic-short", "prompt": [{"role": "user", "content": "Name a color."}]},
        {"id": "synthetic-longer", "prompt": [{"role": "user", "content":
            "In one short sentence, describe a color that someone might notice on a quiet morning."}]},
    ]
    prompts = [encode_prompt(tokenizer, row, config["training"]) for row in synthetic]
    lengths = [len(ids) for ids in prompts]
    if len(set(lengths)) != 2:
        raise RuntimeError("Synthetic generation needs two distinct prompt lengths")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    width = max(lengths)
    padded = torch.full((2, width), pad, dtype=torch.long, device="cuda")
    mask = torch.zeros_like(padded)
    for index, ids in enumerate(prompts):
        padded[index, -len(ids):] = ids.to("cuda")
        mask[index, -len(ids):] = 1
    gen_config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                                  max_new_tokens=16, min_new_tokens=16,
                                  pad_token_id=pad, eos_token_id=config["training"]["stop_token_ids"])
    generation_backends = attention_backends(config["attention_backend"], generation=True)
    with torch.inference_mode(), attention_context(generation_backends):
        if torch.backends.cuda.math_sdp_enabled():
            raise RuntimeError("Synthetic check must use the original CUDA generation policy without math")
        sequence = profile_forward("student_synthetic_masked_generation",
            lambda: student.generate(input_ids=padded, attention_mask=mask, generation_config=gen_config,
                                     cache_implementation="dynamic", logits_to_keep=1,
                                     return_dict_in_generate=False))
    if tuple(sequence.shape) != (2, width + 16):
        raise RuntimeError(f"Unexpected synthetic generation shape {tuple(sequence.shape)}")
    receipts["student_synthetic_masked_generation"].update(
        synthetic_no_scientific_results=True, prompt_lengths=lengths, input_shape=list(padded.shape),
        attention_mask_shape=list(mask.shape), output_shape=list(sequence.shape), new_tokens_per_row=16,
        allowed_sdpa_backends=[str(value) for value in generation_backends])
if any(not math.isfinite(value) for row in rows for key, value in row.items() if isinstance(value, float)):
    raise RuntimeError("Nonfinite fixed probe result")
if not all(row["n"] == 2 for row in domains.values()):
    raise RuntimeError("Wrong per-domain smoke counts")
result = {"status": "passed", "no_optimizer_or_training": True, "seconds": time.monotonic() - start,
          "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
          "fixed_probe_sha256": hashlib.sha256(Path("src/fixed_probe.py").read_bytes()).hexdigest(),
          "contexts": probe.manifest(), "phases": receipts, "domains": domains}
out = Path("stage2-fixed-probe-smoke.json")
temporary = out.with_suffix(".tmp")
temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + chr(10))
temporary.replace(out)
print(json.dumps(result), flush=True)
'''


def main():
    subprocess.run([sys.executable, "-u", "-c", CHILD], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
