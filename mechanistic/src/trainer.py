"""Sequential CPU/GPU model swapping for the bounded two-domain LoRA study.

This module performs real rollouts, frozen-teacher scoring, and optimizer steps.
It provides no benchmark evaluator and makes no accuracy claim. Upstream verl
is not used: batching, memory management, and LoRA are explicit adaptations.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import shutil
import tempfile
import subprocess
import sys
import time
import traceback
from typing import Any

import torch

from .checkpoint import (COUNTERS, FORMAT, capture_rng, fingerprint, latest_boundary,
                         log_offsets, restore_rng, rollback_logs, sha256_file)
from .objectives import domain_allocation
from .device import attention_backends, attention_context

GIB = 1024 ** 3
FULL_PARAMETER_COUNT = 3_075_098_624
TIED_EMBEDDING_PARAMETER_COUNT = 262_668_288
FROZEN_EMBEDDING_TRAINABLE_COUNT = 2_812_430_336
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class BudgetStop(RuntimeError):
    """A controlled stop at a forward or optimizer boundary."""


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class Recorder:
    def __init__(self, output: Path, config: dict, *, pending=False):
        self.output = output
        self.pending = [] if pending else None
        self.started = time.monotonic()
        self.training_deadline = self.started + config["max_wall_seconds"] - config["checkpoint_reserve_seconds"]
        self.stop_requested = False
        self.phase = "initialization"
        self.status = {
            "run_id": config["run_id"], "status": "running", "completed_rollout_batches": 0,
            "optimizer_steps": 0, "generated_tokens": 0, "teacher_scored_tokens": 0,
            "optimizer_tokens": 0, "elapsed_seconds": 0.0, "partial_batch": None,
            "evaluation_performed": False, "accuracy_claim": None,
            "checkpoint_completed_rollout_batches": 0,
            "parameterization": config["parameterization"],
            "optimizer_placement": config["optimizer_placement"],
            "save_full_optimizer": config["save_full_optimizer"],
            "freeze_embeddings": config.get("freeze_embeddings", False),
        }
        self.save()

    def save(self):
        self.status["elapsed_seconds"] = time.monotonic() - self.started
        if self.pending is None:
            write_json(self.output / "status.json", self.status)

    def log(self, event: str, **fields):
        item = {"event": event, "run_id": self.status["run_id"],
                "elapsed_seconds": time.monotonic() - self.started, **fields}
        if self.pending is not None:
            self.pending.append(item)
        else:
            self.append(item)
        print(json.dumps(item, allow_nan=False), flush=True)

    def append(self, item):
        with (self.output / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, allow_nan=False) + "\n")

    def activate(self):
        pending, self.pending = self.pending, None
        for item in pending:
            self.append(item)
        self.save()

    def expired(self):
        return self.stop_requested or time.monotonic() >= self.training_deadline

    def check_budget(self):
        if self.expired():
            raise BudgetStop("Wall-time reserve reached or termination requested")

    @contextmanager
    def timed(self, phase: str, **fields):
        self.phase = phase
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        success = False
        try:
            yield
            torch.cuda.synchronize()
            success = True
        finally:
            self.log("phase", phase=phase, success=success,
                     seconds=time.monotonic() - started,
                     peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                     peak_reserved_gib=torch.cuda.max_memory_reserved() / GIB, **fields)


@dataclass
class Sample:
    row: dict
    ids: torch.Tensor
    prompt_tokens: int
    termination: str
    text: str
    candidate_ids: torch.Tensor | None = None
    old_logps: torch.Tensor | None = None
    teacher_logps: torch.Tensor | None = None
    checker_response: str | None = None
    checker_prefix: str = ""
    teacher_ids: torch.Tensor | None = None
    teacher_prompt_tokens: int | None = None
    verification: dict | None = None

    @property
    def domain(self):
        return self.row["domain"]

    @property
    def length(self):
        return self.ids.shape[1] - self.prompt_tokens


def base_model(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def backbone(model):
    original = base_model(model)
    if not hasattr(original, "model"):
        raise TypeError("Expected the SmolLM3/Llama model.model decoder")
    return original.model


def head(model):
    return base_model(model).get_output_embeddings()


def clear_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def move(model, device: str, rec: Recorder, name: str):
    with rec.timed("model_transfer", model=name, destination=device):
        model.to(device)
        if device == "cpu":
            clear_cuda()


def teacher_mapping(arm: str) -> dict[str, str]:
    return {
        "A": {"math": "math_teacher", "if": "math_teacher"},
        "B": {"math": "if_teacher", "if": "if_teacher"},
        "C": {"math": "math_teacher", "if": "if_teacher"},
    }[arm]


class PromptSchedule:
    def __init__(self, path: Path, seed: int):
        self.domains = {"math": [], "if": []}
        seen = set()
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row.get("id"), (str, int)):
                    raise ValueError(f"Training row {line_number} requires stable id")
                key = str(row["id"])
                if key in seen:
                    raise ValueError(f"Duplicate training id {key!r}")
                seen.add(key)
                domain = row.get("domain")
                if domain not in self.domains:
                    raise ValueError(f"Unknown prompt domain {domain!r}")
                if not isinstance(row.get("prompt"), list) or not row["prompt"]:
                    raise ValueError(f"Prompt {key!r} must be a nonempty chat-message list")
                for message in row["prompt"]:
                    if not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str):
                        raise ValueError(f"Malformed chat message in {key!r}")
                self.domains[domain].append(row)
        if any(not rows for rows in self.domains.values()):
            raise ValueError("Training data must contain both prompt domains")
        self.random = {domain: random.Random(seed + offset) for offset, domain in enumerate(self.domains)}
        self.orders = {domain: [] for domain in self.domains}
        self.cursors = {domain: 0 for domain in self.domains}
        self.epochs = {domain: 0 for domain in self.domains}

    def state_dict(self):
        return {domain: {"random": self.random[domain].getstate(),
                         "order": self.orders[domain].copy(),
                         "cursor": self.cursors[domain], "epoch": self.epochs[domain]}
                for domain in self.domains}

    def load_state_dict(self, state):
        if set(state) != set(self.domains):
            raise ValueError("Checkpoint schedule domains differ")
        for domain, saved in state.items():
            order, cursor, epoch = saved["order"], saved["cursor"], saved["epoch"]
            if (type(cursor) is not int or type(epoch) is not int or epoch < 0
                    or not 0 <= cursor <= len(order)
                    or sorted(order) != (list(range(len(self.domains[domain]))) if epoch else [])):
                raise ValueError(f"Invalid checkpoint schedule for {domain}")
            self.random[domain].setstate(saved["random"])
            self.orders[domain] = order.copy()
            self.cursors[domain], self.epochs[domain] = cursor, epoch

    def next_batch(self, size: int) -> list[dict]:
        result = []
        for domain in ("math", "if"):
            for _ in range(size // 2):
                if self.cursors[domain] >= len(self.orders[domain]):
                    self.orders[domain] = list(range(len(self.domains[domain])))
                    self.random[domain].shuffle(self.orders[domain])
                    self.cursors[domain] = 0
                    self.epochs[domain] += 1
                index = self.orders[domain][self.cursors[domain]]
                self.cursors[domain] += 1
                result.append(self.domains[domain][index])
        return result


def encode_prompt(tokenizer, row: dict, settings: dict) -> torch.Tensor:
    encoded = tokenizer.apply_chat_template(row["prompt"], add_generation_prompt=True,
        tokenize=True, enable_thinking=settings["enable_thinking"])
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    ids = torch.as_tensor(encoded, dtype=torch.long).reshape(-1)
    if len(ids) < 1 or len(ids) > settings["max_prompt_tokens"]:
        raise ValueError(f"Prompt {row['id']!r} has {len(ids)} tokens; no prompt truncation/drop is permitted")
    return ids


def checker_text(tokenizer, row: dict, response_ids: torch.Tensor, settings: dict) -> tuple[str, str]:
    """Mirror evaluation: remove only terminal EOS, restore literal template prefix.

    The generated IDs and training inputs are untouched. No opening tag is
    inferred from response text or from a user-supplied tag inside the prompt.
    """
    tokens = response_ids.reshape(-1).tolist()
    stops = set(settings["stop_token_ids"] or [])
    if tokens and tokens[-1] in stops:
        tokens = tokens[:-1]
    rendered = tokenizer.apply_chat_template(row["prompt"], tokenize=False,
        add_generation_prompt=True, enable_thinking=settings["enable_thinking"])
    without = tokenizer.apply_chat_template(row["prompt"], tokenize=False,
        add_generation_prompt=False, enable_thinking=settings["enable_thinking"])
    suffix = rendered[len(without):] if rendered.startswith(without) else ""
    match = re.search(r"<think>\s*(?:</think>\s*)?$", suffix, re.IGNORECASE)
    prefix = match.group() if match else ""
    return prefix + tokenizer.decode(tokens, skip_special_tokens=False), prefix


def expand_rollout_rows(rows: list[dict], group_size: int, batch_index: int) -> list[dict]:
    """Expand prompt occurrences into independently sampled response requests."""
    expanded = []
    for slot, row in enumerate(rows):
        group_id = f"batch-{batch_index}:slot-{slot}:{row['domain']}:{row['id']}"
        for replica in range(group_size):
            expanded.append({**row, "_group_id": group_id, "_rollout_index": replica,
                             "_rollout_id": f"{group_id}:sample-{replica}"})
    return expanded


PEER_HEADER = (
    "\n\nThe following are other attempts at this same task. "
    "Successful attempts passed the task verifier; unsuccessful attempts failed it. "
    "Use these attempts as reference evidence while assessing the current attempt.\n"
)


def build_teacher_input(tokenizer, sample: Sample, peer_text: str, settings: dict):
    """Modify only a copy of the teacher prompt; append exact response IDs.

    The response is NEVER decoded and re-tokenized to construct scoring inputs.
    The return value is (teacher IDs, teacher prompt length, teacher messages).
    Empty peer text returns the ordinary scoring input unchanged.
    """
    if not peer_text:
        return sample.ids, sample.prompt_tokens, sample.row["prompt"]
    messages = [dict(message) for message in sample.row["prompt"]]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Peer context requires a final user message before the generation prefix")
    messages[-1]["content"] = messages[-1]["content"] + PEER_HEADER + peer_text
    encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
        tokenize=True, enable_thinking=settings["enable_thinking"])
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    prefix = torch.as_tensor(encoded, dtype=torch.long).reshape(-1)
    response_ids = sample.ids[0, sample.prompt_tokens:]
    teacher_ids = torch.cat([prefix, response_ids]).unsqueeze(0)
    if not torch.equal(teacher_ids[0, len(prefix):], response_ids):
        raise RuntimeError("Teacher response-token alignment changed")
    return teacher_ids, len(prefix), messages


def eos_set(model, tokenizer) -> set[int]:
    value = base_model(model).generation_config.eos_token_id
    if value is None:
        value = tokenizer.eos_token_id
    return set(value if isinstance(value, list) else [value]) - {None}


@torch.no_grad()
def generate_batch(model, tokenizer, rows: list[dict], settings: dict, rec: Recorder,
                   attention_backend: str = "auto") -> list[Sample]:
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Deadline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full((input_ids.shape[0],), rec.expired(), dtype=torch.bool, device=input_ids.device)

    rec.check_budget()
    model.eval()
    domain = rows[0]["domain"]
    if any(row["domain"] != domain for row in rows):
        raise ValueError("Generation microbatch must have one domain and one response cap")
    prompts = [encode_prompt(tokenizer, row, settings) for row in rows]
    width = max(len(ids) for ids in prompts)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        raise ValueError("Tokenizer must define PAD or EOS")
    padded = torch.full((len(rows), width), pad, dtype=torch.long, device="cuda")
    attention = torch.zeros_like(padded)
    for index, ids in enumerate(prompts):
        padded[index, -len(ids):] = ids.to("cuda")
        attention[index, -len(ids):] = 1
    cap = settings["max_new_tokens"][domain]
    generation_backends = attention_backends(attention_backend, generation=True)
    with rec.timed("generation", domain=domain, batch_size=len(rows), max_new_tokens=cap,
                   allowed_sdpa_backends=None if generation_backends is None else [
                       str(value) for value in generation_backends]):
        with attention_context(generation_backends):
            output = model.generate(input_ids=padded, attention_mask=attention,
                max_new_tokens=cap, do_sample=True, temperature=settings["temperature"],
                top_p=settings["top_p"], top_k=0, use_cache=True, cache_implementation="dynamic",
                logits_to_keep=1, output_scores=False, return_dict_in_generate=False,
                stopping_criteria=StoppingCriteriaList([Deadline()]), pad_token_id=pad,
                eos_token_id=settings["stop_token_ids"])
    output = output.cpu()
    eos_ids = set(settings["stop_token_ids"])
    samples = []
    for index, row in enumerate(rows):
        response = output[index, width:]
        eos_positions = [position for position, token in enumerate(response.tolist()) if token in eos_ids]
        if eos_positions:
            response = response[:eos_positions[0] + 1]
            termination = "eos"
        elif rec.expired():
            termination = "wall_time_limit"
        elif len(response) >= cap:
            termination = "token_cap"
        else:
            termination = "other_stop"
        if len(response) == 0:
            raise RuntimeError("Generation returned no response token, including EOS")
        ids = torch.cat([prompts[index], response]).unsqueeze(0)
        checked, prefix = checker_text(tokenizer, row, response, settings)
        sample = Sample(row, ids, len(prompts[index]), termination,
                        tokenizer.decode(response, skip_special_tokens=False),
                        checker_response=checked, checker_prefix=prefix)
        samples.append(sample)
    del output, padded, attention
    return samples


@torch.no_grad()
def score(model, sample: Sample, settings: dict, *, choose_candidates: bool):
    from .topk_loss import candidate_log_probs

    model.eval()
    source_ids = sample.ids if choose_candidates or sample.teacher_ids is None else sample.teacher_ids
    prompt_length = sample.prompt_tokens if choose_candidates or sample.teacher_ids is None else sample.teacher_prompt_tokens
    ids = source_ids.to("cuda")
    positions = torch.arange(prompt_length - 1, ids.shape[1] - 1, device="cuda")
    if len(positions) != sample.length:
        raise RuntimeError("Teacher/student score positions do not align with original response")
    hidden = backbone(model)(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    result = candidate_log_probs(hidden[0].index_select(0, positions), head(model),
        candidate_ids=None if choose_candidates else sample.candidate_ids,
        top_k=settings["top_k_candidates"], position_chunk_size=settings["token_chunk"],
        temperature=settings["score_temperature"] if choose_candidates else settings["teacher_score_temperature"])
    if not bool(torch.isfinite(result.log_probs).all()):
        raise FloatingPointError("Nonfinite candidate log probabilities")
    if choose_candidates:
        sample.candidate_ids = result.candidate_ids.cpu()
        sample.old_logps = result.log_probs.cpu()
    else:
        sample.teacher_logps = result.log_probs.cpu()
    del result, hidden, ids, positions


def log_sample(rec: Recorder, sample: Sample, batch: int, teacher: str):
    item = {"batch": batch, "id": sample.row["id"], "domain": sample.domain,
            "rollout_id": sample.row["_rollout_id"], "group_id": sample.row["_group_id"],
            "teacher": teacher, "prompt_tokens": sample.prompt_tokens,
            "response_tokens": sample.length, "termination": sample.termination,
            "prompt": sample.row["prompt"], "response": sample.text,
            "generated_token_ids": sample.ids[0, sample.prompt_tokens:].tolist(),
            "checker_response": sample.checker_response, "checker_prefix": sample.checker_prefix,
            "answer": sample.row.get("answer"), "evaluator": sample.row.get("evaluator"),
            "metadata": sample.row.get("metadata"),
            "training_use_recorded_in_optimizer_events": True}
    with (rec.output / "rollouts.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    rec.log("rollout", **{key: item[key] for key in (
        "batch", "id", "rollout_id", "group_id", "domain", "teacher", "prompt_tokens", "response_tokens", "termination")})
    rec.status["generated_tokens"] += sample.length


def tied_embedding_weight(model, *, expected_frozen=None, expected_parameter=None):
    original = base_model(model)
    weight = original.get_input_embeddings().weight
    if weight is not original.get_output_embeddings().weight:
        raise RuntimeError("Expected one shared tied embedding/output parameter")
    if expected_parameter is not None and weight is not expected_parameter:
        raise RuntimeError("Tied embedding/output parameter identity changed")
    if expected_frozen is not None and weight.requires_grad == expected_frozen:
        raise RuntimeError("Tied embedding/output parameter has the wrong training scope")
    return weight


def configure_full_parameter_scope(student, freeze_embeddings):
    student.requires_grad_(True)
    weight = tied_embedding_weight(student)
    total = sum(parameter.numel() for parameter in student.parameters())
    if total != FULL_PARAMETER_COUNT or weight.numel() != TIED_EMBEDDING_PARAMETER_COUNT:
        raise ValueError(f"Unexpected full or tied embedding parameter count: {total}, {weight.numel()}")
    if freeze_embeddings:
        weight.requires_grad_(False)
    tied_embedding_weight(student, expected_frozen=freeze_embeddings)
    count = sum(parameter.numel() for parameter in student.parameters() if parameter.requires_grad)
    expected = FROZEN_EMBEDDING_TRAINABLE_COUNT if freeze_embeddings else FULL_PARAMETER_COUNT
    if count != expected:
        raise RuntimeError(f"Expected {expected} trainable parameters, got {count}")
    return student


def parameter_digest(model, *, trainable_only) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not trainable_only or parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def trainable_digest(model) -> str:
    return parameter_digest(model, trainable_only=True)


def parameter_layout(model):
    return [(name, tuple(parameter.shape), str(parameter.dtype))
            for name, parameter in model.named_parameters() if parameter.requires_grad]


def fsync_path(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_checkpoint(model, tokenizer, optimizer, schedule, rec: Recorder, label: str,
                    *, identity, keep_last=0):
    directory = rec.output / "checkpoints" / label
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint {directory}")
    kind = "student" if rec.status["parameterization"] == "full" else "adapter"
    exact = identity is not None and rec.status["partial_batch"] is None
    offsets = log_offsets(rec.output) if exact else None
    rng = capture_rng() if exact else None
    temporary = Path(tempfile.mkdtemp(prefix=f".{label}.partial-", dir=directory.parent))
    try:
        model.save_pretrained(temporary, safe_serialization=True)
        tokenizer.save_pretrained(temporary)
        digest = parameter_digest(model, trainable_only=kind == "adapter")
        if exact:
            torch.save({"format": FORMAT, "optimizer": optimizer.state_dict(), "rng": rng,
                        "schedule": schedule.state_dict(), "status": dict(rec.status),
                        "identity": identity, "log_offsets": offsets, "parameter_layout": parameter_layout(model)},
                       temporary / "training_state.pt")
        write_json(temporary / "checkpoint_receipt.json", {
            "checkpoint_format": FORMAT, "exact_resume": exact, "run_id": rec.status["run_id"],
            "optimizer_steps": rec.status["optimizer_steps"],
            "completed_rollout_batches": rec.status["completed_rollout_batches"],
            "partial_batch": rec.status["partial_batch"], f"{kind}_sha256": digest,
            "log_offsets": offsets, "evaluation_performed": False})
        for path in temporary.iterdir():
            if path.is_file():
                fsync_path(path)
        fsync_path(temporary)
        temporary.rename(directory)
        fsync_path(directory.parent)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    rec.status["latest_checkpoint"] = str(directory)
    rec.status["checkpoint_completed_rollout_batches"] = rec.status["completed_rollout_batches"]
    rec.status[f"final_{kind}_sha256"] = digest
    rec.status[f"{kind}_changed"] = digest != rec.status[f"initial_{kind}_sha256"]
    rec.log("checkpoint", path=str(directory), optimizer_steps=rec.status["optimizer_steps"], exact_resume=exact)
    rec.save()
    if keep_last and label.startswith("batch-"):
        # The asynchronous Drive backup holds a shared reader lock while
        # sampling local candidates and copying their files. Commit above is
        # independent of slow transfer, but removing the old source must wait.
        prune_lock = directory.parent / ".prune.lock"
        with prune_lock.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                rec.log("checkpoint_prune_wait", path=str(directory.parent))
                fcntl.flock(lock, fcntl.LOCK_EX)
            candidates = sorted((path for path in directory.parent.glob("batch-*")
                                 if path.is_dir() and re.fullmatch(r"batch-\d+", path.name)
                                 and (path / "checkpoint_receipt.json").is_file()),
                                key=lambda path: int(path.name.split("-")[1]))
            for path in candidates[:-keep_last]:
                try:
                    shutil.rmtree(path)
                except OSError as error:
                    rec.log("checkpoint_prune_failed", path=str(path), reason=str(error))


def gpu_idle_check():
    completed = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    others = []
    for line in completed.stdout.splitlines():
        pid = line.split(",")[0].strip()
        if pid.isdigit() and int(pid) != os.getpid():
            others.append(line)
    return others


def reset_rng(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def verify_optimizer_parameter_identity(student, optimizer):
    """Catch parameter replacement by model transfers before any optimizer use."""
    current = {id(parameter) for parameter in student.parameters() if parameter.requires_grad}
    registered = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    if current != registered:
        raise RuntimeError("Optimizer parameter identity changed after model/device transfer")


def prepare_verifier(config: dict, schedule: PromptSchedule, rec: Recorder):
    """Validate every training label/backend once, reuse a hash-bound receipt."""
    from .verifiers import Verifier

    verifier = Verifier(config["verifier_upstream_root"])
    dependency_versions = {}
    for package in ("math-verify", "langdetect", "nltk"):
        try:
            dependency_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependency_versions[package] = None
    evidence = {
        "data_sha256": rec.status["train_file_sha256"],
        "verifier_code_sha256": sha256_file(Path(__file__).with_name("verifiers.py")),
        "upstream_commit": config.get("upstream_commit"),
        "upstream_root": str(Path(config["verifier_upstream_root"]).resolve()),
        "dependency_versions": dependency_versions,
        "support_policy": {"max_error_rate": config["extensions"]["verifier_error_abort_rate"],
                           "min_error_count": config["extensions"]["verifier_error_min_count"]},
    }
    key = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    cache = Path(config["train_jsonl"]).parent / f"verifier-support-{key[:16]}.json"
    if cache.is_file():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("evidence") == evidence and cached.get("usable") is True:
            verifier.preflight_unscorable = {str(item["id"]) for item in cached["results"]
                                            if item["status"] != "supported"}
            rec.log("verifier_support", cached=True, receipt=str(cache), count=cached["count"])
            return verifier
    statuses = []
    for rows in schedule.domains.values():
        for row in rows:
            rec.check_budget()
            result = verifier.support(row)
            statuses.append({"id": row["id"], "domain": row["domain"], **result.to_dict()})
    failures = [item for item in statuses if item["status"] != "supported"]
    # Sparse metadata failures stay in the common pool and use ordinary-teacher
    # fallback in every grouped arm. A broken backend/domain is a stop, never a
    # reason to silently construct a supported-only peer-training subset.
    extension = config["extensions"]
    broken_domain = any(all(item["status"] != "supported" for item in statuses if item["domain"] == domain)
                        for domain in ("math", "if"))
    too_many = (len(failures) >= extension["verifier_error_min_count"]
                and len(failures) / len(statuses) > extension["verifier_error_abort_rate"])
    usable = not (broken_domain or too_many)
    write_json(cache, {"evidence": evidence, "all_supported": not failures, "usable": usable,
                       "count": len(statuses), "results": statuses})
    rec.log("verifier_support", cached=False, receipt=str(cache), count=len(statuses),
            unsupported_or_error=len(failures))
    if not usable:
        raise RuntimeError(f"Training verifier preflight has {len(failures)} unscorable prompts: {failures[:5]}")
    verifier.preflight_unscorable = {str(item["id"]) for item in failures}
    return verifier


def prepare_peer_contexts(samples: list[Sample], tokenizer, verifier, config: dict, rec: Recorder, batch_index: int):
    """Verify the same complete groups in control/treatment; never filter targets."""
    from .peers import Rollout, render_peer_block, render_peer_context, select_peers

    settings, extension = config["training"], config["extensions"]
    counts = Counter()
    groups: dict[str, list[Sample]] = {}
    for sample in samples:
        rec.check_budget()
        checked = verifier.verify(sample.row, sample.checker_response)
        sample.verification = checked.to_dict()
        counts[checked.status] += 1
        groups.setdefault(sample.row["_group_id"], []).append(sample)
        rec.log("training_verification", batch=batch_index, rollout_id=sample.row["_rollout_id"],
                prompt_id=sample.row["id"], domain=sample.domain, **sample.verification)
    cumulative = Counter(rec.status.get("training_verifier_status_counts", {}))
    cumulative.update(counts)
    rec.status["training_verifier_status_counts"] = dict(cumulative)
    total = sum(cumulative.values())
    errors = sum(value for status, value in cumulative.items() if status not in {"pass", "fail"})
    known_unscorable = getattr(verifier, "preflight_unscorable", set())
    # Count unexpected errors separately from sparse, already-disclosed bad
    # metadata. A known unsupported prompt remains unscored, never relabeled.
    unexpected = sum(sample.verification["status"] not in {"pass", "fail"}
                     and str(sample.row["id"]) not in known_unscorable for sample in samples)
    rec.status["unexpected_training_verifier_errors"] = rec.status.get("unexpected_training_verifier_errors", 0) + unexpected
    unexpected_total = rec.status["unexpected_training_verifier_errors"]
    rec.log("training_verifier_summary", batch=batch_index, batch_counts=dict(counts),
            cumulative_counts=dict(cumulative), error_rate=errors / total,
            unexpected_error_rate=unexpected_total / total)
    if (total >= extension["verifier_error_min_samples"]
        and unexpected_total >= extension["verifier_error_min_count"]
        and unexpected_total / total > extension["verifier_error_abort_rate"]):
        raise RuntimeError(f"Systematic unexpected training-verifier errors: {unexpected_total}/{total}; no errors relabeled as failures")

    context_counts = Counter()
    for group_id, group_samples in groups.items():
        if len(group_samples) != extension["rollouts_per_prompt"]:
            raise RuntimeError("Incomplete rollout group; no partial group is trained")
        records = [Rollout(group_id, sample.row["_rollout_id"],
                    sample.verification["status"] if sample.verification["status"] in {"pass", "fail"} else "error",
                    sample.checker_response) for sample in group_samples]
        block_counts = {record.rollout_id: len(tokenizer.encode(render_peer_block(record), add_special_tokens=False))
                        for record in records if record.verifier_status in {"pass", "fail"}}
        for sample in group_samples:
            rec.check_budget()
            def exact_count(target, text):
                if target.rollout_id != sample.row["_rollout_id"]:
                    raise RuntimeError("Peer callback target mismatch")
                complete, _, _ = build_teacher_input(tokenizer, sample, text, settings)
                return int(complete.shape[1])

            selection = select_peers(records, sample.row["_rollout_id"],
                mode=extension["peer_mode"], seed=config["seed"],
                base_context_tokens=int(sample.ids.shape[1]),
                max_context_tokens=extension["max_teacher_context_tokens"],
                peer_block_token_counts=block_counts, count_complete_context=exact_count)
            context = render_peer_context(selection)
            teacher_ids, prompt_tokens, messages = build_teacher_input(tokenizer, sample, context, settings)
            if teacher_ids.shape[1] != selection.teacher_context_tokens:
                raise RuntimeError("Exact teacher context budget differs from the scoring sequence")
            sample.teacher_ids, sample.teacher_prompt_tokens = teacher_ids, prompt_tokens
            # Strong runtime invariant: only the teacher's prefix may differ.
            if not torch.equal(teacher_ids[0, prompt_tokens:], sample.ids[0, sample.prompt_tokens:]):
                raise RuntimeError("Peer conditioning changed target response token IDs")
            if selection.uses_ordinary_teacher and not torch.equal(teacher_ids, sample.ids):
                raise RuntimeError("Ordinary fallback changed the scoring input")
            context_counts[selection.fallback_reason or "peer_conditioned"] += 1
            log = {
                "batch": batch_index, "rollout_id": sample.row["_rollout_id"], "group_id": group_id,
                "domain": sample.domain, "peer_mode": extension["peer_mode"],
                "verification": sample.verification, "fallback_reason": selection.fallback_reason,
                "positive_peer_ids": [item.rollout_id for item in selection.positive_peers],
                "negative_peer_ids": [item.rollout_id for item in selection.negative_peers],
                "requested_positive_peer_ids": [item.rollout_id for item in selection.requested_positive_peers],
                "requested_negative_peer_ids": [item.rollout_id for item in selection.requested_negative_peers],
                "excluded_error_peer_ids": list(selection.excluded_error_peer_ids),
                "excluded_duplicate_peer_ids": list(selection.excluded_duplicate_peer_ids),
                "eligible_positive_count": selection.eligible_positive_count,
                "eligible_negative_count": selection.eligible_negative_count,
                "base_context_tokens": selection.base_context_tokens,
                "requested_teacher_context_tokens": selection.requested_teacher_context_tokens,
                "teacher_context_tokens": selection.teacher_context_tokens,
                "teacher_prompt_tokens": prompt_tokens, "teacher_messages": messages,
                "response_tokens_unchanged": True, "student_prompt_unchanged": True,
                "teacher_input_ids_sha256": hashlib.sha256(teacher_ids.numpy().tobytes()).hexdigest(),
            }
            with (rec.output / "peer_contexts.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(log, ensure_ascii=False, allow_nan=False) + "\n")
    rec.log("peer_context_summary", batch=batch_index, counts=dict(context_counts),
            targets_retained=len(samples), raw_gap_source="unsmoothed_conditioned_or_fallback_teacher")
    rec.save()


def run(config: dict, *, resume=False) -> int:
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    exact = config["parameterization"] == "lora" or config["save_full_optimizer"]
    if resume and not exact:
        raise ValueError("Exact full-model resume requires save_full_optimizer=true")
    boundary = latest_boundary(output) if resume else None
    if not resume and any((output / name).exists() for name in (
            "status.json", "training.jsonl", "checkpoints")):
        raise FileExistsError("Run output already contains records; choose a fresh run directory or use --resume")
    if not resume:
        write_json(output / "resolved_config.json", config)
    rec = Recorder(output, config, pending=resume)
    student = tokenizer = optimizer = schedule = identity = None
    committed_batches = 0
    state_ready = False
    restored = False
    boundary_save_attempted = None
    return_code = 1
    for signame in ("SIGTERM", "SIGINT"):
        if hasattr(signal, signame):
            signal.signal(getattr(signal, signame), lambda *_: setattr(rec, "stop_requested", True))
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A visible accelerator with BF16 support is required")
        torch.cuda.set_device(0)
        on_hip = bool(torch.version.hip)
        others = [] if on_hip else gpu_idle_check()
        rec.status["gpu_process_check"] = "unavailable on managed HIP runtime" if on_hip else "nvidia-smi"
        if others and not config["training"]["allow_busy_gpu"]:
            raise RuntimeError(f"Other GPU compute processes are active: {others}")
        properties = torch.cuda.get_device_properties(0)
        rec.status["hardware"] = {"gpu": properties.name, "memory_gib": properties.total_memory / GIB}
        rec.status["hardware"]["architecture"] = getattr(properties, "gcnArchName", None)
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        rec.status["initial_device_memory_gib"] = {"free": free_bytes / GIB, "total": total_bytes / GIB}
        rec.status["versions"] = {package: importlib.metadata.version(package)
                                  for package in ("torch", "transformers", "peft", "accelerate")}
        rec.status["versions"]["cuda"] = torch.version.cuda
        rec.status["versions"]["hip"] = torch.version.hip
        rec.status["allocator_backend"] = torch.cuda.get_allocator_backend()
        rec.status["allocator_environment"] = {key: os.environ.get(key) for key in (
            "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")}
        if config.get("allocator_environment") is not None and rec.status["allocator_environment"] != config["allocator_environment"]:
            raise RuntimeError("CUDA allocator environment differs from the frozen training configuration")
        rec.status["train_file_sha256"] = sha256_file(Path(config["train_jsonl"]))
        random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        schedule = PromptSchedule(Path(config["train_jsonl"]), config["seed"])
        rec.status["training_prompt_counts"] = {domain: len(rows) for domain, rows in schedule.domains.items()}
        settings = dict(config["training"])
        checkpoint_state = None
        if exact:
            versions = dict(rec.status["versions"])
            packages = ["safetensors", "tokenizers"]
            if config["extensions"]["rollouts_per_prompt"] > 1:
                packages.extend(("math-verify", "langdetect", "nltk"))
            for package in packages:
                try:
                    versions[package] = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    versions[package] = None
            identity = fingerprint(config, train_hash=rec.status["train_file_sha256"], versions=versions)
            rec.check_budget()
        if boundary:
            checkpoint_dir, receipt = boundary
            committed_batches = receipt["completed_rollout_batches"]
            if not 1 <= committed_batches <= config["max_rollout_batches"]:
                raise ValueError("Checkpoint batch count exceeds configured total target")
            # mmap avoids reading all FP32 optimizer pages into RAM during validation.
            checkpoint_state = torch.load(checkpoint_dir / "training_state.pt", map_location="cpu",
                                          weights_only=True, mmap=True)
            if checkpoint_state.get("format") != FORMAT or checkpoint_state.get("identity") != identity:
                old = checkpoint_state.get("identity", {})
                differences = [key for key, value in identity.items() if old.get(key) != value]
                raise ValueError(f"Incompatible resume identity or checkpoint format: {differences}")
        reload_teachers = config["reload_teachers"]
        resident_student = config["resident_student"]
        rec.status["reload_teachers"] = reload_teachers
        rec.status["resident_student"] = resident_student
        group_size = config["extensions"]["rollouts_per_prompt"]
        verifier = prepare_verifier(config, schedule, rec) if group_size > 1 else None
        mapping = teacher_mapping(config["arm"])
        rec.status["teacher_by_prompt_domain"] = mapping
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["models"]["student"], local_files_only=True)
        if not tokenizer.chat_template:
            raise ValueError("Student tokenizer must have its frozen chat template")
        tokenizer.padding_side = "left"
        vocab = tokenizer.get_vocab()
        rec.status["tokenizer_vocab_sha256"] = hashlib.sha256(
            json.dumps(vocab, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        rec.status["chat_template_sha256"] = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
        def load_model(name):
            with rec.timed("model_load", model=name):
                path = config["models"][name]
                if name == "student" and boundary and config["parameterization"] == "full":
                    path = boundary[0]
                model = AutoModelForCausalLM.from_pretrained(path,
                    local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
                    low_cpu_mem_usage=True)
                model.requires_grad_(False)
                model.eval()
                model.config.use_cache = False
                return model

        models = {}
        for name in ["student"] + sorted(set(mapping.values())):
            rec.check_budget()
            other = AutoTokenizer.from_pretrained(config["models"][name], local_files_only=True)
            if other.get_vocab() != vocab or other.special_tokens_map != tokenizer.special_tokens_map:
                raise ValueError(f"Tokenizer mapping mismatch for {name}")
            if name == "student" or not reload_teachers:
                models[name] = load_model(name)
        if len({model.config.vocab_size for model in models.values()}) != 1:
            raise ValueError("Model vocabulary sizes differ")
        # Model loading can consume RNG; all arms must initialize identical LoRA.
        reset_rng(config["seed"])
        full = config["parameterization"] == "full"
        if full:
            from .full_optimizer import MasterAdamW
            student = configure_full_parameter_scope(models["student"], config["freeze_embeddings"])
            rec.status["total_student_parameters"] = FULL_PARAMETER_COUNT
            rec.status["tied_embedding_parameters"] = TIED_EMBEDDING_PARAMETER_COUNT
        else:
            from peft import LoraConfig, get_peft_model
            student = get_peft_model(models["student"], LoraConfig(r=settings["lora_rank"],
                lora_alpha=settings["lora_alpha"], lora_dropout=0.0, target_modules=TARGET_MODULES,
                bias="none", task_type="CAUSAL_LM"))
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not full and any(parameter.requires_grad for parameter in head(student).parameters()):
            raise RuntimeError("Expected frozen output head")
        named_parameters = [(name, parameter) for name, parameter in student.named_parameters()
                            if parameter.requires_grad]
        parameters = [parameter for _, parameter in named_parameters]
        rec.status["trainable_parameters"] = sum(parameter.numel() for parameter in parameters)
        kind = "student" if full else "adapter"
        if not boundary:
            rec.status[f"initial_{kind}_sha256"] = parameter_digest(student, trainable_only=not full)
        if full:
            optimizer = MasterAdamW(parameters, lr=settings["lr"], placement=config["optimizer_placement"],
                                    parameter_names=[name for name, _ in named_parameters])
            rec.status["optimizer"] = "AdamW with FP32 master weights and moments, BF16 working weights and gradients"
        else:
            optimizer = torch.optim.AdamW(parameters, lr=settings["lr"], weight_decay=0.0, foreach=False)
        if settings["stop_token_ids"] is None:
            settings["stop_token_ids"] = sorted(eos_set(student, tokenizer))
        if not settings["stop_token_ids"]:
            raise ValueError("Generation requires explicit frozen EOS token IDs")
        if any(token >= base_model(student).config.vocab_size for token in settings["stop_token_ids"]):
            raise ValueError("Configured EOS token ID exceeds vocabulary")
        rec.status["generation_eos_token_ids"] = settings["stop_token_ids"]
        if not full:
            rec.status["lora_initialization_seed"] = config["seed"]
        rec.status["rollout_seed_rule"] = "seed + 1000003 * (batch_index + 1)"
        policy = config["attention_backend"]
        rec.status["attention_backend"] = policy
        if boundary:
            checkpoint_dir, receipt = boundary
            if not full:
                from peft import set_peft_model_state_dict
                from peft.utils.save_and_load import load_peft_weights
                result = set_peft_model_state_dict(student, load_peft_weights(str(checkpoint_dir), device="cpu"))
                if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
                    raise ValueError("Checkpoint adapter keys differ from initialized LoRA model")
                # AdamW moves its moments to the parameter device on state load.
                move(student, "cuda", rec, "student")
                verify_optimizer_parameter_identity(student, optimizer)
            previous = checkpoint_state["status"]
            if (previous["run_id"] != config["run_id"] or previous["partial_batch"] is not None
                    or previous["completed_rollout_batches"] != committed_batches
                    or previous["optimizer_steps"] != receipt["optimizer_steps"]
                    or previous["optimizer_steps"] != committed_batches * config["optimizer_updates_per_rollout"]
                    or previous["generation_eos_token_ids"] != settings["stop_token_ids"]
                    or checkpoint_state["log_offsets"] != receipt["log_offsets"]):
                raise ValueError("Checkpoint counters or log offsets disagree with the boundary receipt")
            digest = parameter_digest(student, trainable_only=not full)
            if digest != receipt[f"{kind}_sha256"]:
                raise ValueError("Restored parameter weights differ from the checkpoint digest")
            if checkpoint_state["parameter_layout"] != parameter_layout(student):
                raise ValueError("Checkpoint optimizer parameter order differs")
            optimizer.load_state_dict(checkpoint_state["optimizer"])
            schedule.load_state_dict(checkpoint_state["schedule"])
            if not config["resident_student"]:
                move(student, "cpu", rec, "student")
            restore_rng(checkpoint_state["rng"])
            rollback_logs(output, checkpoint_state["log_offsets"])
            for key in COUNTERS:
                rec.status[key] = previous[key]
            rec.status.update(latest_checkpoint=str(checkpoint_dir), resumed_from_batch=committed_batches,
                              checkpoint_completed_rollout_batches=committed_batches)
            rec.status[f"initial_{kind}_sha256"] = previous[f"initial_{kind}_sha256"]
            rec.status[f"final_{kind}_sha256"] = digest
            rec.status[f"{kind}_changed"] = digest != rec.status[f"initial_{kind}_sha256"]
            rec.activate()
            rec.log("resumed", checkpoint=str(checkpoint_dir), completed_rollout_batches=committed_batches)
            del checkpoint_state
            restored = True
        else:
            reset_rng(config["seed"])
        write_json(output / "resolved_config.json", config)
        rec.save()
        state_ready = True
        with attention_context(attention_backends(policy, generation=False)):
            probe = None
            if config.get("fixed_probe") is not None:
                from .fixed_probe import CONTROLS, KL_DEFINITION, PREFIX, FixedPosition2Probe, preserve_rng

                with preserve_rng():
                    probe = FixedPosition2Probe.prepare(config, schedule, tokenizer, settings)
                    probe_manifest = {"dev_sha256": sha256_file(Path(config["fixed_probe"]["dev_jsonl"])),
                                      "sampling_seed": config["fixed_probe"]["seed"],
                                      "prefix_token_ids": PREFIX, "control_token_ids": CONTROLS,
                                      "kl_definition": KL_DEFINITION, "teacher_mapping": mapping,
                                      "rows": probe.manifest()}
                    manifest_path = output / "fixed_probe_manifest.json"
                    # The resume fingerprint already binds dev content, tokenizer/model,
                    # probe settings and code. Recreate a missing copy after a verified restore.
                    if boundary and manifest_path.exists():
                        if json.loads(manifest_path.read_text()) != json.loads(json.dumps(probe_manifest)):
                            raise ValueError("Resumed position-2 probe manifest differs from original")
                    write_json(manifest_path, probe_manifest)
                    for teacher_name in sorted(set(mapping.values())):
                        rec.check_budget()
                        teacher = load_model(teacher_name) if reload_teachers else models[teacher_name]
                        if teacher.config.vocab_size != base_model(student).config.vocab_size:
                            raise ValueError("Probe teacher and student vocabulary sizes differ")
                        move(teacher, "cuda", rec, teacher_name)
                        with rec.timed("fixed_probe_teacher_cache", teacher=teacher_name):
                            probe.cache_teacher(teacher, teacher_name, mapping)
                        if reload_teachers:
                            del teacher
                            clear_cuda()
                        else:
                            move(teacher, "cpu", rec, teacher_name)
                    if not boundary:
                        move(student, "cuda", rec, "student")
                        report_fixed_probe(probe, student, rec, -1)
                        if not resident_student:
                            move(student, "cpu", rec, "student")
            for batch_index in range(committed_batches, config["max_rollout_batches"]):
                rec.check_budget()
                # Never start a known-too-long cycle merely to hit the wall cap.
                previous_duration = rec.status.get("last_batch_seconds")
                if previous_duration and time.monotonic() + 1.15 * previous_duration >= rec.training_deadline:
                    raise BudgetStop("Insufficient remaining time for another measured full rollout batch")
                rec.status["partial_batch"] = {"index": batch_index, "completed_minibatches": 0}
                batch_started = time.monotonic()
                batch_seed = config["seed"] + 1000003 * (batch_index + 1)
                reset_rng(batch_seed)
                rec.log("rollout_batch_start", batch=batch_index, rollout_seed=batch_seed,
                        rollouts_per_prompt=group_size, trajectory_batch_size=settings["rollout_batch_size"])
                base_rows = schedule.next_batch(settings["rollout_batch_size"] // group_size)
                rows = expand_rollout_rows(base_rows, group_size, batch_index)
                move(student, "cuda", rec, "student")
                verify_optimizer_parameter_identity(student, optimizer)
                samples = []
                for domain in ("math", "if"):
                    domain_rows = [row for row in rows if row["domain"] == domain]
                    for start in range(0, len(domain_rows), settings["generation_batch_size"]):
                        generated = generate_batch(student, tokenizer,
                            domain_rows[start:start + settings["generation_batch_size"]], settings, rec, policy)
                        for sample in generated:
                            log_sample(rec, sample, batch_index, mapping[domain])
                        samples.extend(generated)
                rec.check_budget()
                for sample in samples:
                    rec.check_budget()
                    with rec.timed("student_candidate_scores", domain=sample.domain, tokens=sample.length):
                        score(student, sample, settings, choose_candidates=True)
                if not resident_student:
                    move(student, "cpu", rec, "student")
                if group_size > 1:
                    prepare_peer_contexts(samples, tokenizer, verifier, config, rec, batch_index)
                for teacher_name in sorted(set(mapping.values())):
                    rec.check_budget()
                    teacher = load_model(teacher_name) if reload_teachers else models[teacher_name]
                    if teacher.config.vocab_size != base_model(student).config.vocab_size:
                        raise ValueError("Teacher output vocabulary size differs from student's")
                    move(teacher, "cuda", rec, teacher_name)
                    for sample in samples:
                        if mapping[sample.domain] != teacher_name:
                            continue
                        rec.check_budget()
                        with rec.timed("teacher_candidate_scores", domain=sample.domain,
                                       teacher=teacher_name, tokens=sample.length,
                                       context_tokens=int((sample.teacher_ids if sample.teacher_ids is not None else sample.ids).shape[1])):
                            score(teacher, sample, settings, choose_candidates=False)
                        rec.status["teacher_scored_tokens"] += sample.length
                    if reload_teachers:
                        del teacher
                        clear_cuda()
                    else:
                        move(teacher, "cpu", rec, teacher_name)
                rec.check_budget()
                allocation = compute_allocation(samples, config)
                rec.log("domain_allocation", batch=batch_index, **allocation)
                move(student, "cuda", rec, "student")
                verify_optimizer_parameter_identity(student, optimizer)
                train_rollout_batch(student, optimizer, samples, allocation, config, rec, batch_index)
                rec.status["completed_rollout_batches"] += 1
                rec.status["partial_batch"] = None
                if probe is not None:
                    with preserve_rng():
                        report_fixed_probe(probe, student, rec, batch_index)
                rec.status["last_batch_seconds"] = time.monotonic() - batch_started
                rec.log("rollout_batch_complete", batch=batch_index,
                    optimizer_steps=rec.status["optimizer_steps"],
                    termination_counts=dict(Counter(sample.termination for sample in samples)),
                    generated_tokens=sum(sample.length for sample in samples))
                rec.save()
                every = settings["checkpoint_every_batches"]
                count = batch_index + 1
                if (every and count % every == 0) or (exact and count == config["max_rollout_batches"]):
                    boundary_save_attempted = count
                    save_checkpoint(student, tokenizer, optimizer, schedule, rec, f"batch-{count:05d}",
                                    identity=identity, keep_last=config.get("keep_last_checkpoints", 0))
                    committed_batches = count
                if not resident_student:
                    move(student, "cpu", rec, "student")
                del samples
        rec.status["status"] = "complete"
        return_code = 0
    except BudgetStop as error:
        rec.status["status"] = "stopped_time_limit"
        rec.status["stop_reason"] = str(error)
        # A partial batch never supersedes a resumable committed boundary.
        return_code = 2
    except BaseException as error:
        rec.status["status"] = "failed"
        rec.status["failure"] = {"phase": rec.phase, "type": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc()}
        return_code = 1
    finally:
        count = rec.status["completed_rollout_batches"]
        if state_ready and rec.status["optimizer_steps"] > 0:
            try:
                if exact and rec.status["partial_batch"] is None and count > committed_batches and count != boundary_save_attempted:
                    save_checkpoint(student, tokenizer, optimizer, schedule, rec, f"batch-{count:05d}",
                                    identity=identity, keep_last=config.get("keep_last_checkpoints", 0))
                elif not exact and (count > committed_batches or rec.status["partial_batch"] is not None):
                    save_checkpoint(student, tokenizer, optimizer, schedule, rec, "final", identity=None)
            except BaseException as error:
                rec.status["checkpoint_failure"] = {"type": type(error).__name__, "message": str(error)}
                rec.status["status"] = "failed"
                return_code = 1
        if not resume or restored:
            rec.save()
            rec.log("run_finished", status=rec.status["status"],
                    completed_rollout_batches=rec.status["completed_rollout_batches"],
                    optimizer_steps=rec.status["optimizer_steps"], return_code=return_code)
        elif "failure" in rec.status:
            print(rec.status["failure"]["traceback"], file=sys.stderr)
        else:
            print(rec.status.get("stop_reason", "Resume initialization interrupted"), file=sys.stderr)
    return return_code


def report_fixed_probe(probe, student, rec, batch_index):
    with rec.timed("fixed_position2_probe", batch=batch_index):
        domains, rows = probe.measure(student)
    rec.log("fixed_position2_probe", batch=batch_index, domains=domains, rows=rows)


# These two functions use the audited objective helper shared with CPU/GPU
# parity tests. They are defined below to keep model lifecycle code independent.
def compute_allocation(samples: list[Sample], config: dict) -> dict:
    from .topk_loss import build_candidate_rewards

    counts = {"math": 0, "if": 0}
    gap_sums = {"math": 0.0, "if": 0.0}
    for sample in samples:
        if sample.old_logps is None or sample.teacher_logps is None:
            raise ValueError("Every rollout requires aligned student and teacher scores")
        # Raw rollout-time signal is deliberately identical for R on/off and
        # smoothing on/off. Hold resulting coefficients fixed for all K steps.
        raw = build_candidate_rewards(sample.old_logps, sample.teacher_logps,
                                      refresh=False, topd_alpha=None)
        gap_sums[sample.domain] += float(raw.sum(dim=-1).abs().sum())
        counts[sample.domain] += sample.length
    gaps = {domain: gap_sums[domain] / counts[domain] for domain in counts}
    mechanisms = config["mechanisms"]
    return domain_allocation(counts, gaps,
        token_share_balancing=mechanisms["token_share_balancing"],
        gap_following=mechanisms["gap_following"])


def train_rollout_batch(student, optimizer, samples, allocation, config, rec, batch_index):
    from .topk_loss import chunked_topk_ppo_backward

    settings = config["training"]
    student.train()
    full = config["parameterization"] == "full"
    freeze_embeddings = config.get("freeze_embeddings", False)
    embedding_weight = tied_embedding_weight(student, expected_frozen=freeze_embeddings) if full else None
    parameters = [parameter for parameter in student.parameters() if parameter.requires_grad]
    by_domain = {domain: [sample for sample in samples if sample.domain == domain] for domain in ("math", "if")}
    if len(by_domain["math"]) != len(by_domain["if"]):
        raise ValueError("Optimizer batches must preserve the planned balanced prompt schedule")
    half = settings["minibatch_size"] // 2
    step_in_batch = 0
    for epoch in range(settings["ppo_epochs"]):
        for offset in range(0, len(by_domain["math"]), half):
            # A minibatch is the safe interruption boundary. No interruption
            # occurs between its backward passes and completed optimizer step.
            rec.check_budget()
            group = by_domain["math"][offset:offset + half] + by_domain["if"][offset:offset + half]
            total_tokens = sum(sample.length for sample in group)
            optimizer.zero_grad(set_to_none=True)
            sample_metrics = []
            with rec.timed("optimizer_minibatch", batch=batch_index, epoch=epoch,
                           step_in_batch=step_in_batch, valid_tokens=total_tokens):
                for sample in group:
                    ids = sample.ids.to("cuda")
                    positions = torch.arange(sample.prompt_tokens - 1, ids.shape[1] - 1, device="cuda")
                    hidden = backbone(student)(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
                    metrics = chunked_topk_ppo_backward(hidden, head(student), sample.candidate_ids,
                        sample.old_logps, sample.teacher_logps,
                        torch.ones(sample.length, dtype=torch.bool, device="cuda"),
                        domain_weights=allocation["weights"][sample.domain],
                        response_positions=positions, normalizer=total_tokens,
                        position_chunk_size=settings["token_chunk"], temperature=settings["score_temperature"],
                        refresh=config["mechanisms"]["reward_refresh"], clip_eps=settings["clip_ratio"],
                        dual_clip=3.0, topd_alpha=config["topd_alpha"])
                    if not all(math.isfinite(value) for value in metrics.values()):
                        raise FloatingPointError("Nonfinite loss diagnostic")
                    sample_metrics.append({"id": sample.row["id"], "rollout_id": sample.row["_rollout_id"],
                        "group_id": sample.row["_group_id"], "domain": sample.domain,
                        "domain_weight": allocation["weights"][sample.domain], **metrics})
                    del hidden, positions, ids
                if any(parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
                       for parameter in parameters):
                    raise FloatingPointError("Nonfinite student gradient")
                grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, settings["grad_clip"]))
                if not math.isfinite(grad_norm):
                    raise FloatingPointError("Nonfinite gradient norm")
                if full:
                    tied_embedding_weight(student, expected_frozen=freeze_embeddings, expected_parameter=embedding_weight)
                    if freeze_embeddings and embedding_weight.grad is not None:
                        raise RuntimeError("Frozen tied embedding unexpectedly received gradients")
                optimizer.step()
                if full:
                    tied_embedding_weight(student, expected_frozen=freeze_embeddings, expected_parameter=embedding_weight)
                optimizer.zero_grad(set_to_none=True)
                if any(not bool(torch.isfinite(parameter).all()) for parameter in parameters):
                    raise FloatingPointError("Nonfinite updated student parameter")
            step_in_batch += 1
            rec.status["optimizer_steps"] += 1
            rec.status["optimizer_tokens"] += total_tokens
            rec.status["partial_batch"]["completed_minibatches"] = step_in_batch
            rec.log("optimizer_step", batch=batch_index, epoch=epoch,
                step_in_batch=step_in_batch, optimizer_step=rec.status["optimizer_steps"],
                loss=sum(item["loss"] for item in sample_metrics), gradient_norm=grad_norm,
                gradient_clipped=grad_norm > settings["grad_clip"], valid_tokens=total_tokens,
                learning_rate=settings["lr"], samples=sample_metrics)
            rec.save()
    if step_in_batch != config["optimizer_updates_per_rollout"]:
        raise RuntimeError("Observed optimizer-update count differs from resolved configuration")
