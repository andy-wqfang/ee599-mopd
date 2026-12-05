"""Adapters for official math and instruction-following checkers.

No LLM inference or network access occurs here. Unsupported metadata, missing
dependencies, and checker exceptions are never converted into wrong answers.
Use a pinned Open-MOPD checkout for its AIME extractor and IF registries.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping


class UnsupportedVerifier(ValueError):
    pass


EXACT_THINK_PREFIX = "<think>\n</think>"
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def nemotron_answer_text_for_constraints(text: str) -> str:
    """Match upstream reward_score/instruction_following.py preprocessing.

    The exact empty prefix is removed only once, preserving every subsequent
    think block and all whitespace except immediately following CR/LF. Without
    that prefix, remove only the first complete think block and strip edges.
    This deliberately differs from benchmark common.py's all-block removal.
    """
    stripped = str(text or "").lstrip()
    if stripped.startswith(EXACT_THINK_PREFIX):
        return stripped[len(EXACT_THINK_PREFIX):].lstrip("\r\n")
    return THINK_BLOCK_RE.sub("", stripped, count=1).strip()


@dataclass(frozen=True)
class VerificationResult:
    status: str
    score: float | None
    evaluator: str
    reason: str | None = None
    constraint_results: tuple[bool, ...] = ()
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def json_object(value: Any, name: str) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise UnsupportedVerifier(f"invalid_{name}_json") from exc
    if not isinstance(value, Mapping):
        raise UnsupportedVerifier(f"{name}_must_be_object")
    return dict(value)


def raw_user_prompt(record: Mapping[str, Any]) -> str:
    original = record.get("original_prompt")
    if isinstance(original, str) and original.strip():
        return original
    extra = json_object(record.get("extra_info"), "extra_info")
    if isinstance(extra.get("raw_prompt"), str) and extra["raw_prompt"].strip():
        return extra["raw_prompt"]
    prompt = record.get("prompt")
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, (list, tuple)):
        return "\n\n".join(str(m.get("content", "")) for m in prompt if m.get("role") == "user")
    raise UnsupportedVerifier("missing_user_prompt")


def evaluator_name(record: Mapping[str, Any]) -> str:
    name = str(record.get("evaluator") or "").lower()
    aliases = {"aime_dynamic": "open_mopd_aime", "aime": "open_mopd_aime",
               "nemotron_if_rl": "nemotron_if", "instruction_following": "nemotron_if",
               "ifeval_aligned": "ifeval", "ifbench_test": "ifbench"}
    if name:
        return aliases.get(name, name)
    if record.get("domain") == "math":
        return "math_verify"
    if record.get("data_source") == "nemotron_if_rl":
        return "nemotron_if"
    raise UnsupportedVerifier("missing_evaluator")


def constraint_spec(record: Mapping[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    """Decode both official benchmark metadata and Nemotron training metadata."""
    meta = json_object(record.get("metadata"), "metadata")
    extra = json_object(record.get("extra_info"), "extra_info")
    source = next((v for v in (meta, extra, record) if v.get("instruction_id_list")), None)
    if source is None:
        raise UnsupportedVerifier("missing_instruction_id_list")
    ids = source["instruction_id_list"]
    if not isinstance(ids, (list, tuple)) or not ids or not all(isinstance(x, str) and x for x in ids):
        raise UnsupportedVerifier("invalid_instruction_id_list")
    raw_kwargs = source.get("kwargs")
    if raw_kwargs is None:
        raw_kwargs = source.get("instruction_kwargs_json")
    if isinstance(raw_kwargs, str):
        try:
            raw_kwargs = json.loads(raw_kwargs)
        except json.JSONDecodeError as exc:
            raise UnsupportedVerifier("invalid_constraint_kwargs_json") from exc
    if not isinstance(raw_kwargs, (list, tuple)) or len(raw_kwargs) != len(ids):
        raise UnsupportedVerifier("constraint_kwargs_length_mismatch")
    kwargs = []
    for item in raw_kwargs:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except json.JSONDecodeError as exc:
                raise UnsupportedVerifier("invalid_constraint_kwargs_json") from exc
        item = {} if item is None else item
        if not isinstance(item, Mapping):
            raise UnsupportedVerifier("constraint_kwargs_must_be_objects")
        kwargs.append({str(k): int(v) if isinstance(v, float) and v.is_integer() else v
                       for k, v in item.items() if v is not None})
    return list(ids), kwargs


@lru_cache(maxsize=16)
def _load_file(path: str, package: bool = False):
    file = Path(path)
    if not file.is_file():
        raise UnsupportedVerifier(f"upstream_file_missing:{file}")
    name = "_ee599_verifier_" + hashlib.sha256(str(file.resolve()).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(
        name, file, submodule_search_locations=[str(file.parent)] if package else None)
    if spec is None or spec.loader is None:
        raise UnsupportedVerifier(f"cannot_import:{file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


@lru_cache(maxsize=1)
def _prime_language_detector() -> None:
    # Google's checker catches a detector exception and may treat it as a pass.
    # Prime profiles synchronously and deterministically before any checking.
    import langdetect
    langdetect.DetectorFactory.seed = 0
    langdetect.detect("This sentence initializes the language detection profiles.")


def resolve_ifbench_checkout(upstream_root: Path) -> Path | None:
    """Find the official external checkout used by Open-MOPD's IFBench scorer.

    Open-MOPD does not vendor this registry in its tracked source. Honor its
    OPENOPD_IFBENCH_REPO override first; a sibling vendor/ifbench is also useful
    for the portable experiment checkout. Never silently replace a bad explicit
    override with a different installed version.
    """
    override = os.environ.get("OPENOPD_IFBENCH_REPO")
    candidates = ([Path(override).expanduser()] if override else [
        upstream_root / "evals/verifier/third_party/repos/ifbench",
        upstream_root / "third_party/repos/ifbench",
        upstream_root.parent / "ifbench",
    ])
    for candidate in candidates:
        candidate = candidate.resolve()
        if (candidate / "ifbench/instructions_registry.py").is_file():
            return candidate
    if override:
        raise UnsupportedVerifier(f"invalid_ifbench_checkout:{Path(override)}")
    return None


def _ifbench_registry(upstream_root: Path):
    checkout = resolve_ifbench_checkout(upstream_root)
    if checkout is not None:
        # The official package uses absolute `from ifbench import ...` imports;
        # isolated synthetic module names cannot load it faithfully.
        existing = sys.modules.get("ifbench")
        if existing is not None:
            origin = getattr(existing, "__file__", None)
            if origin is None or not Path(origin).resolve().is_relative_to(checkout):
                raise UnsupportedVerifier("ifbench_module_already_loaded_from_different_location")
        if str(checkout) not in sys.path:
            sys.path.insert(0, str(checkout))
    module = importlib.import_module("ifbench.instructions_registry")
    if checkout is not None and not Path(module.__file__).resolve().is_relative_to(checkout):
        raise UnsupportedVerifier("ifbench_registry_loaded_from_different_location")
    return module.INSTRUCTION_DICT


class Verifier:
    """Official checker adapters with explicit pass/fail/error/unsupported results.

    Math training uses Math-Verify symbolic verification (not string equality).
    AIME evaluation calls the released Open-MOPD AIME scorer unchanged. IF uses
    the actual official registry classes. Benchmarks remove all complete think
    blocks; Nemotron follows its training reward's separate first-block policy.
    Nemotron success is explicitly a binary adaptation: content_ok AND its exact
    empty-think prefix, corresponding to the source tiered score of 1.0. The
    source's 0/0.2/0.8/1 tiered score is diagnostic, not our binary score. Checker
    errors stay unscored; no optional semantic judge or reward shaping runs.
    """
    def __init__(self, upstream_root: str | Path | None = None):
        self.upstream_root = Path(upstream_root).resolve() if upstream_root else None

    def _root(self) -> Path:
        if self.upstream_root is None:
            raise UnsupportedVerifier("upstream_root_required")
        return self.upstream_root

    def _registry(self, evaluator: str):
        root = self._root()
        _prime_language_detector()
        if evaluator == "nemotron_if":
            path = root / "training/third_party/verifiable-instructions/verifiable_instructions/__init__.py"
        elif evaluator == "ifeval":
            path = root / "evals/verifier/score_functions/instruction_following/google_ifeval/__init__.py"
        elif evaluator == "ifbench":
            return _ifbench_registry(root)
        else:
            raise UnsupportedVerifier(f"unknown_if_evaluator:{evaluator}")
        package = _load_file(str(path), package=True)
        return importlib.import_module(package.__name__ + ".instructions_registry").INSTRUCTION_DICT

    def _instructions(self, record: Mapping[str, Any], evaluator: str):
        ids, kwargs = constraint_spec(record)
        registry = self._registry(evaluator)
        prompt = raw_user_prompt(record)
        built = []
        for key, supplied in zip(ids, kwargs):
            if key not in registry:
                raise UnsupportedVerifier(f"unknown_instruction:{key}")
            instruction = registry[key](key)
            allowed = instruction.get_instruction_args_keys() if hasattr(instruction, "get_instruction_args_keys") else None
            current = dict(supplied)
            if allowed is not None:
                current = {k: v for k, v in current.items() if k in allowed}
                missing = set(allowed) - set(current) - {"prompt"}
                if missing:
                    # Avoid random argument generation in upstream defaults.
                    raise UnsupportedVerifier(f"missing_constraint_args:{key}:{','.join(sorted(missing))}")
            instruction.build_description(**current)
            if evaluator != "nemotron_if" and hasattr(instruction, "get_instruction_args"):
                args = instruction.get_instruction_args()
                if args and "prompt" in args:
                    instruction.build_description(prompt=prompt)
            built.append(instruction)
        return built

    @staticmethod
    def _math_backend():
        from math_verify import parse, verify, ExprExtractionConfig, LatexExtractionConfig
        # Old versions silently swallow checker timeouts. Require explicit errors.
        if "raise_on_error" not in inspect.signature(parse).parameters or "raise_on_error" not in inspect.signature(verify).parameters:
            raise UnsupportedVerifier("math_verify_version_lacks_explicit_error_handling")
        return parse, verify, ExprExtractionConfig, LatexExtractionConfig

    def support(self, record: Mapping[str, Any]) -> VerificationResult:
        """Validate metadata/backend without scoring a model response."""
        name = "unknown"
        try:
            name = evaluator_name(record)
            if name == "math_verify":
                self._parse_gold(record)
            elif name == "open_mopd_aime":
                self._aime_scorer()
                if not str(record.get("answer", "")).strip():
                    raise UnsupportedVerifier("missing_math_answer")
            elif name in {"nemotron_if", "ifeval", "ifbench"}:
                self._instructions(record, name)
            else:
                raise UnsupportedVerifier(f"unsupported_evaluator:{name}")
            return VerificationResult("supported", None, name)
        except (UnsupportedVerifier, ImportError, ModuleNotFoundError) as exc:
            return VerificationResult("unsupported", None, name, f"{type(exc).__name__}:{exc}")
        except Exception as exc:
            return VerificationResult("error", None, name, f"{type(exc).__name__}:{exc}")

    def _parse_gold(self, record):
        parse, verify, expr, latex = self._math_backend()
        reward = json_object(record.get("reward_model"), "reward_model")
        answer = record.get("answer")
        if answer is None or str(answer).strip() == "":
            answer = reward.get("ground_truth")
        if answer is None or str(answer).strip() == "":
            raise UnsupportedVerifier("missing_math_answer")
        gold = parse("\\boxed{" + str(answer) + "}", extraction_config=[latex()],
                     fallback_mode="no_fallback", raise_on_error=True)
        if not gold:
            raise UnsupportedVerifier("unparseable_gold_answer")
        return gold, parse, verify, expr, latex

    def _aime_scorer(self):
        return _load_file(str(self._root() / "evals/verifier/score_functions/math/aime.py")).score_aime_row

    def verify(self, record: Mapping[str, Any], response: str) -> VerificationResult:
        name = "unknown"
        try:
            if not isinstance(response, str):
                raise UnsupportedVerifier("response_must_be_text")
            name = evaluator_name(record)
            if name == "math_verify":
                gold, parse, verify, expr, latex = self._parse_gold(record)
                pred = parse(response, extraction_config=[latex(), expr()],
                             fallback_mode="no_fallback", raise_on_error=True)
                if not pred:
                    return VerificationResult("fail", 0.0, name, "unparseable_prediction")
                passed = bool(verify(gold, pred, raise_on_error=True))
                return VerificationResult("pass" if passed else "fail", float(passed), name)
            if name == "open_mopd_aime":
                if not str(record.get("answer", "")).strip():
                    raise UnsupportedVerifier("missing_math_answer")
                passed = bool(self._aime_scorer()({"completion": response, "answer": record["answer"]}))
                return VerificationResult("pass" if passed else "fail", float(passed), name)
            if name not in {"nemotron_if", "ifeval", "ifbench"}:
                raise UnsupportedVerifier(f"unsupported_evaluator:{name}")
            instructions = self._instructions(record, name)
            # Do not apply benchmark preprocessing to Nemotron: its exact empty
            # prefix path preserves any later think block and post-prefix spaces.
            answer_text = (nemotron_answer_text_for_constraints(response) if name == "nemotron_if"
                           else THINK_BLOCK_RE.sub("", response).strip())
            # Nemotron's released _evaluate_constraints passes even empty text
            # directly to each official checker. Benchmarks reject empty output.
            checks = tuple((name == "nemotron_if" or bool(answer_text))
                           and bool(item.check_following(answer_text)) for item in instructions)
            format_ok = response.lstrip().startswith(EXACT_THINK_PREFIX)
            content_ok = all(checks)
            passed = content_ok and (format_ok if name == "nemotron_if" else True)
            details = {"content_ok": content_ok, "think_format_ok": format_ok,
                       "instruction_accuracy": sum(checks) / len(checks)}
            if name == "nemotron_if":
                details.update({"success_definition": "binary_adaptation_content_ok_and_exact_think_format",
                                "source_tiered_score": 1.0 if content_ok and format_ok else
                                                       0.8 if content_ok else 0.2 if format_ok else 0.0,
                                "answer_text_policy": "exact_empty_prefix_else_first_complete_think_block",
                                "answer_empty": not bool(answer_text.strip()),
                                "source_optional_semantic_and_length_guards_applied": False})
            return VerificationResult("pass" if passed else "fail", float(passed), name,
                                      constraint_results=checks,
                                      details=details)
        except (UnsupportedVerifier, ImportError, ModuleNotFoundError) as exc:
            return VerificationResult("unsupported", None, name, f"{type(exc).__name__}:{exc}")
        except Exception as exc:
            return VerificationResult("error", None, name, f"{type(exc).__name__}:{exc}")


def summarize_results(results: list[VerificationResult]) -> dict[str, Any]:
    """Keep checker failures visible; refuse a complete score if any are unscored."""
    total = len(results)
    correct = sum(r.status == "pass" for r in results)
    unscored = sum(r.status not in {"pass", "fail"} for r in results)
    return {"total": total, "correct": correct, "unscored": unscored,
            "complete": bool(total) and unscored == 0,
            "accuracy": correct / total if total and not unscored else None,
            "statuses": {s: sum(r.status == s for r in results) for s in ("pass", "fail", "error", "unsupported")}}
