"""Deterministic, teacher-only peer-context selection for the MOPD extension.

This module does not generate responses, verify answers, tokenize text, train a
model, or filter training targets. Callers supply completed rollout records and
token counts measured with the actual teacher tokenizer.

Budget policy is deliberately all-or-fallback: select up to two successful peers
and one failed peer, then use ordinary expert OPD if that complete peer context
does not fit. Never truncate a response or silently change a mixed treatment into
a success-only treatment. Missing peer classes are allowed and reported.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Callable, Literal, Mapping, Sequence


PeerMode = Literal["none", "success_only", "success_failure"]
VerifierStatus = Literal["pass", "fail", "error"]
FallbackReason = Literal[
    "no_context_control",
    "target_verifier_error",
    "no_eligible_peers",
    "peer_context_overflow",
]


@dataclass(frozen=True)
class Rollout:
    prompt_id: str
    rollout_id: str
    verifier_status: VerifierStatus
    text: str


@dataclass(frozen=True)
class PeerSelection:
    """One record per target, including targets requiring ordinary-OPD fallback.

    requested_* records the deterministic selection before the context-budget
    check. positive_peers and negative_peers contain only evidence actually used.
    The target remains available through ``target`` in every result.
    """

    target: Rollout
    mode: PeerMode
    requested_positive_peers: tuple[Rollout, ...]
    requested_negative_peers: tuple[Rollout, ...]
    positive_peers: tuple[Rollout, ...]
    negative_peers: tuple[Rollout, ...]
    eligible_positive_count: int
    eligible_negative_count: int
    excluded_error_peer_ids: tuple[str, ...]
    excluded_duplicate_peer_ids: tuple[str, ...]
    fallback_reason: FallbackReason | None
    base_context_tokens: int
    requested_teacher_context_tokens: int
    teacher_context_tokens: int
    max_context_tokens: int

    @property
    def uses_peer_context(self) -> bool:
        return bool(self.positive_peers or self.negative_peers)

    @property
    def uses_ordinary_teacher(self) -> bool:
        return not self.uses_peer_context


def render_peer_block(peer: Rollout) -> str:
    """Render evidence for the teacher, never for the student's generation input.

    Values must be passed as data through the model adapter. This textual
    delimiter is not a security boundary against instructions inside responses.
    Tokenize this exact block when supplying ``peer_block_token_counts``.
    """
    if peer.verifier_status not in ("pass", "fail"):
        raise ValueError("A verifier-error response cannot be rendered as peer evidence")
    label = "successful" if peer.verifier_status == "pass" else "unsuccessful"
    return (
        f"\n<peer_attempt status=\"{label}\">\n"
        f"{peer.text}\n"
        "</peer_attempt>\n"
    )


def render_peer_context(selection: PeerSelection) -> str:
    """Return the selected teacher-only evidence, or empty text for fallback."""
    return "".join(
        render_peer_block(peer)
        for peer in selection.positive_peers + selection.negative_peers
    )


def _check_count(value: int, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer token count")
    if value < (1 if positive else 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")


def _validate_group(rollouts: Sequence[Rollout], target_id: str) -> Rollout:
    if not rollouts:
        raise ValueError("A rollout group must not be empty")
    prompt_ids: set[str] = set()
    seen_ids: set[str] = set()
    labels_by_text: dict[str, set[str]] = {}
    target = None
    for row in rollouts:
        if not isinstance(row, Rollout):
            raise TypeError("Every rollout must be a Rollout record")
        if not isinstance(row.prompt_id, str) or not row.prompt_id:
            raise ValueError("prompt_id must be a nonempty string")
        if not isinstance(row.rollout_id, str) or not row.rollout_id:
            raise ValueError("rollout_id must be a nonempty string")
        if row.rollout_id in seen_ids:
            raise ValueError(f"Duplicate rollout_id: {row.rollout_id}")
        if row.verifier_status not in ("pass", "fail", "error"):
            raise ValueError(f"Invalid verifier status: {row.verifier_status}")
        if not isinstance(row.text, str):
            raise ValueError("Rollout text must be a string")
        prompt_ids.add(row.prompt_id)
        seen_ids.add(row.rollout_id)
        if row.verifier_status != "error":
            labels_by_text.setdefault(row.text, set()).add(row.verifier_status)
        if row.rollout_id == target_id:
            target = row
    if len(prompt_ids) != 1:
        raise ValueError("Peers must belong to the same prompt_id")
    if any(len(labels) > 1 for labels in labels_by_text.values()):
        raise ValueError("Identical response text has conflicting verifier labels")
    if target is None:
        raise ValueError(f"Target rollout_id is not present: {target_id}")
    return target


def _choose(
    pool: Sequence[Rollout], count: int, seed: int, prompt_id: str,
    target_id: str, stream: str,
) -> tuple[Rollout, ...]:
    # Separate RNG streams ensure adding failures never changes positive peers.
    key = repr((seed, prompt_id, target_id, stream)).encode("utf-8")
    derived_seed = int.from_bytes(hashlib.sha256(key).digest(), "big")
    shuffled = sorted(pool, key=lambda row: row.rollout_id)
    random.Random(derived_seed).shuffle(shuffled)
    return tuple(shuffled[:count])


def select_peers(
    rollouts: Sequence[Rollout],
    target_id: str,
    *,
    mode: PeerMode,
    seed: int,
    base_context_tokens: int,
    max_context_tokens: int,
    peer_block_token_counts: Mapping[str, int],
    count_complete_context: Callable[[Rollout, str], int] | None = None,
) -> PeerSelection:
    """Select same-prompt leave-one-out peers without dropping the target.

    ``base_context_tokens`` includes the original teacher prompt, full target,
    chat template, and special tokens. ``peer_block_token_counts`` contains
    tokenizer-measured lengths of complete rendered evidence blocks, including
    labels and separators, keyed by rollout ID. No character-length estimates
    are made. Additive counts are only exact when the adapter constructs the
    sequence from those token blocks. If it retokenizes concatenated text, pass
    ``count_complete_context`` to measure the exact assembled teacher sequence;
    that count takes precedence and must include the full target and template.

    Empty-text, target-identical, and duplicate-text peers cannot provide
    independent evidence. The lexicographically first ID represents duplicate
    peer text. Error peers are excluded; an errored target is retained with
    ordinary-OPD fallback. Contradictory labels for identical text fail closed.
    The caller must also validate teacher/student scoring-token alignment.
    """
    if mode not in ("none", "success_only", "success_failure"):
        raise ValueError(f"Unknown peer mode: {mode}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    _check_count(base_context_tokens, "base_context_tokens")
    _check_count(max_context_tokens, "max_context_tokens", positive=True)
    if base_context_tokens > max_context_tokens:
        raise ValueError("Ordinary teacher context already exceeds the context limit")
    target = _validate_group(rollouts, target_id)

    positives: list[Rollout] = []
    negatives: list[Rollout] = []
    error_ids: list[str] = []
    duplicate_ids: list[str] = []
    seen_texts = {target.text}
    for row in sorted(rollouts, key=lambda item: item.rollout_id):
        if row.rollout_id == target_id:
            continue
        if row.verifier_status == "error":
            error_ids.append(row.rollout_id)
            continue
        if not row.text.strip() or row.text in seen_texts:
            duplicate_ids.append(row.rollout_id)
            continue
        seen_texts.add(row.text)
        (positives if row.verifier_status == "pass" else negatives).append(row)

    requested_positive: tuple[Rollout, ...] = ()
    requested_negative: tuple[Rollout, ...] = ()
    reason: FallbackReason | None = None
    if mode == "none":
        reason = "no_context_control"
    elif target.verifier_status == "error":
        reason = "target_verifier_error"
    else:
        requested_positive = _choose(
            positives, 2, seed, target.prompt_id, target_id, "positive"
        )
        if mode == "success_failure":
            requested_negative = _choose(
                negatives, 1, seed, target.prompt_id, target_id, "negative"
            )
        if not (requested_positive or requested_negative):
            reason = "no_eligible_peers"

    requested_peers = requested_positive + requested_negative
    requested_total = base_context_tokens
    for peer in requested_peers:
        if peer.rollout_id not in peer_block_token_counts:
            raise ValueError(f"Missing tokenizer count for peer {peer.rollout_id}")
        count = peer_block_token_counts[peer.rollout_id]
        _check_count(count, f"peer_block_token_counts[{peer.rollout_id}]", positive=True)
        requested_total += count

    if requested_peers and count_complete_context is not None:
        text = "".join(render_peer_block(peer) for peer in requested_peers)
        exact_total = count_complete_context(target, text)
        _check_count(exact_total, "complete teacher context tokens", positive=True)
        if exact_total < base_context_tokens:
            raise ValueError("Complete context count must include the full base context")
        requested_total = exact_total

    if requested_total > max_context_tokens:
        reason = "peer_context_overflow"
    used_positive = requested_positive if reason is None else ()
    used_negative = requested_negative if reason is None else ()
    return PeerSelection(
        target=target,
        mode=mode,
        requested_positive_peers=requested_positive,
        requested_negative_peers=requested_negative,
        positive_peers=used_positive,
        negative_peers=used_negative,
        eligible_positive_count=len(positives),
        eligible_negative_count=len(negatives),
        excluded_error_peer_ids=tuple(error_ids),
        excluded_duplicate_peer_ids=tuple(duplicate_ids),
        fallback_reason=reason,
        base_context_tokens=base_context_tokens,
        requested_teacher_context_tokens=requested_total,
        teacher_context_tokens=requested_total if reason is None else base_context_tokens,
        max_context_tokens=max_context_tokens,
    )


def select_all_peers(
    rollouts: Sequence[Rollout],
    *,
    mode: PeerMode,
    seed: int,
    base_context_tokens_by_target: Mapping[str, int],
    max_context_tokens: int,
    peer_block_token_counts: Mapping[str, int],
    count_complete_context: Callable[[Rollout, str], int] | None = None,
) -> tuple[PeerSelection, ...]:
    """Return exactly one selection per input target, in input order.

    All input records must be from one prompt group. This helper never selects
    only successful targets or discards no-context/error targets.
    """
    if not rollouts:
        raise ValueError("A rollout group must not be empty")
    results = []
    for target in rollouts:
        if target.rollout_id not in base_context_tokens_by_target:
            raise ValueError(f"Missing base context count for target {target.rollout_id}")
        results.append(select_peers(
            rollouts, target.rollout_id, mode=mode, seed=seed,
            base_context_tokens=base_context_tokens_by_target[target.rollout_id],
            max_context_tokens=max_context_tokens,
            peer_block_token_counts=peer_block_token_counts,
            count_complete_context=count_complete_context,
        ))
    return tuple(results)
