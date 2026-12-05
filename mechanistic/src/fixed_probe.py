"""Read-only, teacher-top-16 position-2 probe at fixed development prompts."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .checkpoint import capture_rng, restore_rng

PREFIX = (128002, 198)
CONTROLS = {"think_close": 128003, "okay": 33413, "im_end": 128012}
DOMAINS = ("math", "if")
K = 16
KL_DEFINITION = (
    "KL(teacher || student) in nats conditional on the same 16 vocabulary IDs, "
    "selected by the teacher's highest position-2 logits. Both distributions "
    "are normalized over these 16 IDs. Full-vocabulary mass on those IDs is "
    "reported separately. The additional top16_plus_tail KL retains tail mass "
    "as one OTHER bucket. All probe logits use temperature 1."
)


def select_rows(dev_path, train_rows, seed):
    """Freeze 16 per domain by sorting stable IDs before seed-specific sampling."""
    train_ids = {str(row["id"]) for row in train_rows}
    train_prompts = {json.dumps(row["prompt"], sort_keys=True) for row in train_rows}
    dev = {domain: [] for domain in DOMAINS}
    seen = set()
    for line in Path(dev_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = str(row["id"])
        if key in seen or key in train_ids or json.dumps(row["prompt"], sort_keys=True) in train_prompts:
            raise ValueError(f"Probe dev row {key!r} is duplicate or overlaps training")
        seen.add(key)
        dev[row["domain"]].append(row)
    selected = []
    for offset, domain in enumerate(DOMAINS):
        if len(dev[domain]) < K:
            raise ValueError(f"Probe requires at least {K} dev rows in {domain}")
        selected.extend(random.Random(seed + offset).sample(
            sorted(dev[domain], key=lambda row: str(row["id"])), K))
    return selected


@contextmanager
def preserve_rng():
    import numpy as np

    state = capture_rng()
    numpy_state = np.random.get_state()
    try:
        yield
    finally:
        restore_rng(state)
        np.random.set_state(numpy_state)


@contextmanager
def eval_only(model):
    # Preserve even intentionally heterogeneous module training flags.
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        for module, mode in modes:
            module.training = mode


def fixed_probe_attention_context():
    # Training scoring uses unpadded single sequences and intentionally
    # allows only Flash on CUDA. This read-only probe pads several distinct
    # prompts and needs a backend that accepts an explicit padding mask.
    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        backends.append(SDPBackend.CUDNN_ATTENTION)
    backends.append(SDPBackend.MATH)
    return sdpa_kernel(backends, set_priority=True)


def log_buckets(log_probs, ids):
    """Exact 16 selected-token log probs plus one log sum over their complement."""
    selected = log_probs.gather(-1, ids)
    other = log_probs.scatter(-1, ids, float("-inf")).logsumexp(-1, keepdim=True)
    return torch.cat([selected, other], dim=-1)


def kl_from_logps(teacher, student):
    def kl(p, q):
        terms = torch.where(p.isneginf(), 0.0, p.exp() * (p - q))
        return terms.sum(-1).clamp_min(0.0)

    return {
        "teacher_top16_kl_nats": kl(teacher[:, :K].log_softmax(-1), student[:, :K].log_softmax(-1)),
        "teacher_top16_plus_tail_kl_nats": kl(teacher, student),
        "teacher_top16_mass": teacher[:, :K].exp().sum(-1),
        "student_mass_on_teacher_top16": student[:, :K].exp().sum(-1),
    }


@dataclass
class FixedPosition2Probe:
    rows: list
    inputs: list
    pad_id: int
    batch_size: int
    teachers: dict

    @classmethod
    def prepare(cls, config, schedule, tokenizer, settings):
        from .trainer import encode_prompt

        probe_config = config["fixed_probe"]
        rows = select_rows(probe_config["dev_jsonl"],
                           [row for rows in schedule.domains.values() for row in rows],
                           probe_config["seed"])
        if not settings["enable_thinking"]:
            raise ValueError("Position-2 probe expects enable_thinking=true")
        if tokenizer.encode("<think>\n", add_special_tokens=False) != list(PREFIX):
            raise ValueError("Unexpected tokenizer mapping for <think> followed by newline")
        if tokenizer.encode("</think>", add_special_tokens=False) != [CONTROLS["think_close"]]:
            raise ValueError("Unexpected tokenizer mapping for </think>")
        if tokenizer.encode("Okay", add_special_tokens=False) != [CONTROLS["okay"]]:
            raise ValueError("Unexpected tokenizer mapping for Okay")
        if tokenizer.encode("<|im_end|>", add_special_tokens=False) != [CONTROLS["im_end"]]:
            raise ValueError("Unexpected tokenizer mapping for <|im_end|>")
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        if pad_id is None:
            raise ValueError("Probe requires a pad or EOS token")
        inputs = []
        for row in rows:
            ids = encode_prompt(tokenizer, row, settings)
            if PREFIX[0] in ids[-2:].tolist():
                raise ValueError(f"Prompt {row['id']} already contains an assistant think prefill")
            inputs.append(torch.cat([ids, torch.tensor(PREFIX)]))
        return cls(rows, inputs, pad_id, probe_config["batch_size"], {})

    def manifest(self):
        return [{"id": row["id"], "domain": row["domain"], "input_tokens": len(ids),
                 "input_ids_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest()}
                for row, ids in zip(self.rows, self.inputs, strict=True)]

    def _forward(self, model, indices):
        from .trainer import backbone, head

        device = next(model.parameters()).device
        for start in range(0, len(indices), self.batch_size):
            chunk = indices[start:start + self.batch_size]
            lens = torch.tensor([len(self.inputs[i]) for i in chunk], device=device)
            input_ids = torch.nn.utils.rnn.pad_sequence(
                [self.inputs[i] for i in chunk], batch_first=True, padding_value=self.pad_id).to(device)
            attention_mask = torch.arange(input_ids.shape[1], device=device)[None, :] < lens[:, None]
            with fixed_probe_attention_context():
                hidden = backbone(model)(input_ids=input_ids, attention_mask=attention_mask,
                                         use_cache=False, return_dict=True).last_hidden_state
            # Only one output-vocabulary projection per row, not an entire prompt.
            last = hidden[torch.arange(len(chunk), device=device), lens - 1]
            log_probs = head(model)(last).float().log_softmax(-1)
            yield chunk, log_probs

    def cache_teacher(self, model, name, mapping):
        indices = [i for i, row in enumerate(self.rows) if mapping[row["domain"]] == name]
        with eval_only(model):
            for chunk, log_probs in self._forward(model, indices):
                candidates = log_probs.topk(K, dim=-1).indices
                buckets = log_buckets(log_probs, candidates)
                for index, ids, lp in zip(chunk, candidates.cpu(), buckets.cpu(), strict=True):
                    self.teachers[index] = (name, ids, lp)

    def measure(self, model):
        if len(self.teachers) != len(self.rows):
            raise RuntimeError("Fixed teacher cache does not cover every prompt")
        per_row = []
        with eval_only(model):
            for chunk, full_logps in self._forward(model, list(range(len(self.rows)))):
                teacher_ids = torch.stack([self.teachers[i][1] for i in chunk]).to(full_logps.device)
                teacher_buckets = torch.stack([self.teachers[i][2] for i in chunk]).to(full_logps.device)
                student_buckets = log_buckets(full_logps, teacher_ids)
                metrics = kl_from_logps(teacher_buckets, student_buckets)
                metrics.update({f"log_p_{name}": full_logps[:, token] for name, token in CONTROLS.items()})
                values = {key: tensor.tolist() for key, tensor in metrics.items()}
                for j, i in enumerate(chunk):
                    row = self.rows[i]
                    per_row.append({"id": row["id"], "domain": row["domain"],
                                    "teacher": self.teachers[i][0],
                                    **{key: series[j] for key, series in values.items()}})
        return {domain: {"n": len(selected),
                         "teacher": selected[0]["teacher"],
                         **{key: sum(row[key] for row in selected) / len(selected) for key in values}}
                for domain in DOMAINS
                if (selected := [row for row in per_row if row["domain"] == domain])}, per_row
