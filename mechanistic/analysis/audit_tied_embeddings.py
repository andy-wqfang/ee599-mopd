#!/usr/bin/env python3
"""Read-only, CPU-only structural audit of a verified full SmolLM3 export."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import stat
import sys

import torch
from safetensors import SafetensorError, safe_open


MODEL_LOCK = Path(__file__).resolve().parents[1] / "configs/model-lock.json"
MODEL_LOCK_SHA256 = "15e1dd847de8ca920c1186dc8553294c2a3a30bfb7d6334c61195d98054c1301"
TOKEN_ROWS = (128002, 128003, 128012, 33413, 198)
ALIASES = ("model.embed_tokens.weight", "lm_head.weight")
INTEGER_VIEWS = {"BF16": torch.int16, "F16": torch.int16, "F32": torch.int32, "F64": torch.int64}
WEIGHT_NAME = re.compile(r"model(?:-(\d+)-of-(\d+))?\.safetensors")
INDEX = "model.safetensors.index.json"
MAX_JSON_BYTES = 8 * 1024**2
SCOPE = ("Descriptive checkpoint differences only. The matrix is tied across input embeddings and output "
         "projection, and hidden states can also change. These differences do not isolate a causal output-row "
         "effect, establish intermediate training behavior, or measure evaluation performance.")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def fingerprint(path):
    item = path.stat(follow_symlinks=False)
    require(stat.S_ISREG(item.st_mode), f"Not a regular, non-symlink file: {path}")
    return item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def read_json(path, expected_sha=None):
    before = fingerprint(path)
    require(before[2] <= MAX_JSON_BYTES, f"Unexpectedly large JSON metadata: {path}")
    with path.open("rb") as handle:
        data = handle.read(MAX_JSON_BYTES + 1)
    require(len(data) == before[2] and fingerprint(path) == before, f"File changed while being read: {path}")
    if expected_sha is not None:
        require(is_sha(expected_sha) and hashlib.sha256(data).hexdigest() == expected_sha,
                f"Independently pinned SHA-256 mismatch: {path}")
    return json.loads(data, object_pairs_hook=unique_object)


def verified_inventory(directory, inventory, *, exact):
    require(directory.is_dir() and isinstance(inventory, dict) and "config.json" in inventory,
            f"Missing model directory or config inventory: {directory}")
    present = {path.name for path in directory.iterdir()}
    require(not exact or set(inventory) == present, f"Restored checkpoint inventory differs: {directory}")
    weights = {name for name in present if name.endswith((".safetensors", ".bin"))}
    require(weights and weights == {name for name in inventory if name.endswith((".safetensors", ".bin"))},
            f"Weight inventory differs: {directory}")
    matched = [WEIGHT_NAME.fullmatch(name) for name in sorted(weights)]
    require(all(matched), f"Unexpected full-weight filenames: {directory}")
    parts = [match.groups() for match in matched]
    if parts == [(None, None)]:
        require(INDEX not in present, f"Unexpected shard index: {directory}")
    else:
        require(all(first and last for first, last in parts) and {int(last) for _, last in parts} == {len(parts)}
                and {int(first) for first, _ in parts} == set(range(1, len(parts) + 1)) and INDEX in inventory,
                f"Incomplete or inconsistent weight shards: {directory}")
    fingerprints = {}
    for name, entry in sorted(inventory.items()):
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) and isinstance(entry, dict)
                and set(entry) == {"bytes", "sha256"} and type(entry["bytes"]) is int and entry["bytes"] > 0
                and is_sha(entry["sha256"]), f"Invalid manifest entry: {name}")
        path = directory / name
        before = fingerprint(path)
        require(before[2] == entry["bytes"], f"Verified file size mismatch: {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        require(digest == entry["sha256"] and fingerprint(path) == before, f"Verified file identity mismatch: {path}")
        fingerprints[path] = before
    return weights, fingerprints


def open_embeddings(stack, directory, weight_names):
    config = read_json(directory / "config.json")
    require(config.get("model_type") == "smollm3" and config.get("tie_word_embeddings") is True,
            f"Expected explicit tied SmolLM3 config: {directory}")
    shape = (config["vocab_size"], config["hidden_size"])
    require(all(type(size) is int and size > 0 for size in shape), f"Invalid tied matrix geometry: {directory}")
    tensors, names, dtype = {}, {}, None
    for filename in sorted(weight_names):
        file = stack.enter_context(safe_open(directory / filename, framework="pt", device="cpu"))
        for key in file.keys():
            require(key not in names, f"Duplicate serialized tensor {key}: {directory}")
            names[key] = filename
            if key not in ALIASES:
                continue
            tensor = file.get_slice(key)
            require(tuple(tensor.get_shape()) == shape, f"Wrong tied tensor shape for {key}: {directory}")
            require(tensor.get_dtype() in INTEGER_VIEWS and (dtype is None or dtype == tensor.get_dtype()),
                    f"Unsupported or inconsistent tied tensor dtype for {key}: {directory}")
            dtype = tensor.get_dtype()
            tensors[key] = tensor
    if INDEX in {path.name for path in directory.iterdir()}:
        require(read_json(directory / INDEX)["weight_map"] == names, f"Shard index disagrees with headers: {directory}")
    require(tensors, f"No recognized serialized tied tensor: {directory}")
    return shape, dtype, tensors, {name: names[name] for name in tensors}


@dataclass
class Stats:
    count: int = 0
    changed: int = 0
    base_sq: float = 0.0
    checkpoint_sq: float = 0.0
    update_sq: float = 0.0
    update_abs: float = 0.0
    update_max_abs: float = 0.0

    def add(self, base, checkpoint, bit_changes):
        self.count += base.numel()
        self.changed += bit_changes.count_nonzero().item()
        self.base_sq += base.square().sum().item()
        self.checkpoint_sq += checkpoint.square().sum().item()
        delta = checkpoint.sub(base)
        self.update_sq += delta.square().sum().item()
        delta.abs_()
        self.update_abs += delta.sum().item()
        self.update_max_abs = max(self.update_max_abs, delta.max().item())

    def report(self):
        base_norm, update_norm = math.sqrt(self.base_sq), math.sqrt(self.update_sq)
        return {"elements": self.count, "bitwise_changed_elements": self.changed,
                "changed_element_fraction": self.changed / self.count, "bitwise_equal": self.changed == 0,
                "base_l2": base_norm, "checkpoint_l2": math.sqrt(self.checkpoint_sq), "update_l2": update_norm,
                "relative_update_l2": update_norm / base_norm if base_norm else None,
                "update_rms": math.sqrt(self.update_sq / self.count), "mean_abs_update": self.update_abs / self.count,
                "max_abs_update": self.update_max_abs}


def compare(base, checkpoint, *, chunk_rows, rows):
    shape, dtype, base_tensors, base_names = base
    new_shape, new_dtype, new_tensors, new_names = checkpoint
    require(shape == new_shape and dtype == new_dtype, "Base and checkpoint tied matrix shape or dtype mismatch")
    require(1 <= chunk_rows <= 2048 and all(0 <= row < shape[0] for row in rows), "Invalid chunk size or token rows")
    view = INTEGER_VIEWS[dtype]

    def chunk(tensors, start, stop, side):
        primary = next(key for key in ALIASES if key in tensors)
        value = tensors[primary][start:stop, :]
        for key, tensor in tensors.items():
            if key != primary:
                require(torch.equal(value.view(view), tensor[start:stop, :].view(view)),
                        f"{side} duplicate tied tensors disagree bitwise in rows {start}–{stop - 1}")
        return value

    total = Stats()
    selected = {row: Stats() for row in rows}
    for start in range(0, shape[0], chunk_rows):
        stop = min(start + chunk_rows, shape[0])
        a, b = chunk(base_tensors, start, stop, "Base"), chunk(new_tensors, start, stop, "Checkpoint")
        changed = a.view(view).ne(b.view(view))
        a, b = a.to(torch.float64), b.to(torch.float64)
        require(torch.isfinite(a).all().item() and torch.isfinite(b).all().item(),
                f"Nonfinite tied matrix values in rows {start}–{stop - 1}")
        total.add(a, b, changed)
        for row, metrics in selected.items():
            if start <= row < stop:
                i = row - start
                metrics.add(a[i], b[i], changed[i])
    return {"shape": list(shape), "safetensors_dtype": dtype,
            "base_serialized_names": base_names, "checkpoint_serialized_names": new_names,
            "whole_matrix": total.report(), "token_rows": {str(row): metrics.report() for row, metrics in selected.items()}}


@torch.inference_mode()
def audit(base, checkpoint, pack, pack_sha, resolved_config, *, chunk_rows=256, rows=TOKEN_ROWS):
    require(base != checkpoint, "Base and checkpoint must be separate directories")
    lock = read_json(MODEL_LOCK, MODEL_LOCK_SHA256)["student"]
    proof = read_json(pack, pack_sha)
    require(proof.get("format") == 1 and proof.get("parameterization") == "full"
            and proof.get("codec") == "MOPD-checkpoint-delta-v1+gzip",
            "Expected a verified weights-only full pack receipt")
    base_files = lock["weights"] | lock["metadata"]
    pinned_base = {"files": base_files, "model_lock_sha256": MODEL_LOCK_SHA256,
                   "repo_id": lock["repo_id"], "revision": lock["revision"]}
    require(proof["base"] == pinned_base, "Source pack receipt does not name the pinned student base")
    resolved_sha = proof["run_metadata_sha256"]["resolved_config.json"]
    require(is_sha(resolved_sha), "Missing pinned resolved config digest")
    resolved = read_json(resolved_config, resolved_sha)
    frozen = resolved.get("freeze_embeddings")
    require(type(frozen) is bool and resolved["run_id"] == proof["run_id"]
            and resolved["parameterization"] == "full" and resolved["model_revisions"]["student"] == lock["revision"],
            "Resolved training config differs from the source pack receipt")
    new_files = proof["reconstructed_files"]
    identity = proof["checkpoint_identity"]
    require("checkpoint_receipt.json" in new_files and set(identity) == {"checkpoint_format", "optimizer_steps",
            "completed_rollout_batches", "student_sha256"} and is_sha(identity["student_sha256"]),
            "Missing terminal checkpoint identity")
    terminal = read_json(checkpoint / "checkpoint_receipt.json", new_files["checkpoint_receipt.json"]["sha256"])
    require(terminal["run_id"] == proof["run_id"] and terminal["partial_batch"] is None
            and all(terminal[key] == expected for key, expected in identity.items()),
            "Terminal checkpoint receipt differs from source pack receipt")
    base_weights, base_fps = verified_inventory(base, base_files, exact=False)
    new_weights, new_fps = verified_inventory(checkpoint, new_files, exact=True)
    with ExitStack() as stack:
        before = open_embeddings(stack, base, base_weights)
        after = open_embeddings(stack, checkpoint, new_weights)
        figures = compare(before, after, chunk_rows=chunk_rows, rows=rows)
    require(all(fingerprint(file) == expected for file, expected in (base_fps | new_fps).items()),
            "Model inputs changed during the audit")
    outcome = "descriptive_only"
    if frozen:
        outcome = "frozen_exact_match" if figures["whole_matrix"]["bitwise_equal"] else "frozen_matrix_violation"
    return {"schema_version": 1, "outcome": outcome, "run_id": resolved["run_id"], "freeze_embeddings": frozen,
            "checkpoint_identity": identity, "pack_receipt_sha256": pack_sha, "resolved_config_sha256": resolved_sha,
            "base_revision": lock["revision"], "model_lock_sha256": MODEL_LOCK_SHA256,
            "verified_base_files": base_files, "verified_checkpoint_files": new_files,
            "estimate_definition": "Changes count distinct stored element bits. Updates use checkpoint minus base in float64. "
                                   "Relative update L2 is the update norm divided by the base norm (null if zero).",
            "scope": SCOPE, **figures}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "checkpoint", "pack-receipt", "resolved-config", "output-json"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--pack-receipt-sha256", required=True, help="SHA-256 from an independent verified source")
    parser.add_argument("--chunk-rows", type=int, default=256, help="Rows per CPU chunk, 1–2048 (default 256)")
    args = parser.parse_args(argv)
    try:
        base, checkpoint = (path.resolve(strict=True) for path in (args.base, args.checkpoint))
        output = args.output_json.parent.resolve(strict=True) / args.output_json.name
        require(not any(output.is_relative_to(model) for model in (base, checkpoint)), "Report must be outside model directories")
        require(not output.exists() and not output.is_symlink(), f"Report already exists: {output}")
        torch.set_num_threads(1)
        result = audit(base, checkpoint, args.pack_receipt, args.pack_receipt_sha256, args.resolved_config,
                       chunk_rows=args.chunk_rows)
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        print(f"{result['run_id']}: {result['outcome']} ({output})")
        return 2 if result["outcome"] == "frozen_matrix_violation" else 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, SafetensorError) as error:
        print(f"Audit could not verify checkpoint: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
