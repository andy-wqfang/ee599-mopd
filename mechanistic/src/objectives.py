"""Portable numerical references for trainer parity checks, not a GPU trainer.

The domain allocator follows the source-supported Open-MOPD multiply rule at
commit 4809a96cf85a869106ff0ff3f37d0a51e12010ae when token balancing is enabled.
Independent gap allocation without token balancing is an explicit extension.
The TOP-D helper implements only the immediate proximal reward transform;
it is not full TOP-D (which also has returns, group normalization, and PPO).
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Iterable, Mapping


def _finite_real(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def topd_reward(log_ratio: float, alpha: float) -> float:
    """Return log((1-alpha) + alpha*exp(log_ratio)) without exp overflow.

    ``log_ratio`` is log(p_teacher)-log(p_student), before domain/probability
    weighting. Alpha is the teacher probability-mixture weight, 0 < alpha <= 1.
    Callers must specify which student policy supplied that probability. This
    helper neither refreshes feedback nor changes rollout importance ratios.
    """
    z = _finite_real(log_ratio, "log_ratio")
    alpha = _finite_real(alpha, "alpha")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must satisfy 0 < alpha <= 1")
    if alpha == 1.0:
        return z
    log_teacher_term = math.log(alpha) + z
    log_student_term = math.log1p(-alpha)
    large = max(log_teacher_term, log_student_term)
    small = min(log_teacher_term, log_student_term)
    return large + math.log1p(math.exp(small - large))


def topd_rewards(log_ratios: Iterable[float], alpha: float) -> list[float]:
    """Apply the immediate transform to a sequence of unweighted log ratios."""
    # Validate alpha even for an empty sequence.
    topd_reward(0.0, alpha)
    return [topd_reward(value, alpha) for value in log_ratios]


def domain_allocation(
    token_counts: Mapping[str, int],
    raw_mean_abs_gaps: Mapping[str, float] | None = None,
    *,
    token_share_balancing: bool = False,
    gap_following: bool = False,
    gap_clip: tuple[float, float] = (0.05, 20.0),
    gap_epsilon: float = 1e-12,
) -> dict[str, object]:
    """Compute per-PROMPT-domain coefficients and auditable token-share logs.

    ``token_counts`` must contain every expected prompt domain, with positive
    valid-loss response-position counts. Zero-token domains are rejected so a
    missing domain cannot silently change the target mixture. Keys must not be
    teacher IDs: arms A/B still have two prompt domains but one assigned teacher.

    The upstream raw magnitude is a domain mean over valid response positions
    of ``abs(sum(candidate_rewards))``. It is NOT ``sum(abs(candidate_rewards))``
    or a verified capability measure. Supply those already-aggregated values.

    For D domains, s_d=N_d/sum(N), b_d=(1/D)/s_d if S else 1. The reference gap
    is sum(b_d*m_d)/sum(b_d), matching the inspected helper. If G, use the
    epsilon-floored gap/reference ratio clipped to gap_clip; otherwise use 1.
    Normalize b_d*g_d by its token-weighted mean. All-zero gaps therefore have
    factors 1 and preserve the S-only allocation. No moving average is applied.

    These are rollout-batch coefficients. A trainer must hold them fixed across
    that batch's inner updates, keep valid masks unchanged, and apply its own
    distributed/gradient-accumulation normalization correctly. Weighted token
    share is nominal loss mass, not measured gradient contribution.
    """
    if not token_counts:
        raise ValueError("token_counts must include at least one prompt domain")
    if not isinstance(token_share_balancing, bool) or not isinstance(gap_following, bool):
        raise ValueError("mechanism toggles must be booleans")

    counts: dict[str, int] = {}
    for domain, count in token_counts.items():
        if not isinstance(domain, str) or not domain:
            raise ValueError("prompt domain keys must be non-empty strings")
        if isinstance(count, bool) or not isinstance(count, Integral) or count <= 0:
            raise ValueError(f"token count for {domain!r} must be a positive integer")
        counts[domain] = int(count)

    if len(gap_clip) != 2:
        raise ValueError("gap_clip must contain a lower and upper bound")
    clip_low = _finite_real(gap_clip[0], "gap_clip lower bound")
    clip_high = _finite_real(gap_clip[1], "gap_clip upper bound")
    if not 0 < clip_low <= 1 <= clip_high:
        raise ValueError("gap_clip must satisfy 0 < lower <= 1 <= upper")
    epsilon = _finite_real(gap_epsilon, "gap_epsilon")
    if epsilon <= 0:
        raise ValueError("gap_epsilon must be positive")

    gaps: dict[str, float] | None = None
    if raw_mean_abs_gaps is not None:
        if set(raw_mean_abs_gaps) != set(counts):
            raise ValueError("raw gaps must have exactly the prompt domains in token_counts")
        gaps = {}
        for domain, value in raw_mean_abs_gaps.items():
            gap = _finite_real(value, f"raw gap for {domain!r}")
            if gap < 0:
                raise ValueError("raw mean absolute gaps must be nonnegative")
            gaps[domain] = gap
    elif gap_following:
        raise ValueError("gap_following requires raw_mean_abs_gaps for every domain")

    total = sum(counts.values())
    shares = {domain: count / total for domain, count in counts.items()}
    if any(share == 0.0 for share in shares.values()):
        raise ValueError("token counts exceed usable floating-point dynamic range")
    target = 1.0 / len(counts)
    base = {
        domain: target / share if token_share_balancing else 1.0
        for domain, share in shares.items()
    }
    if not all(math.isfinite(value) for value in base.values()):
        raise ValueError("base coefficients exceed usable floating-point range")

    reference = None
    if gaps is not None:
        # Scale each sum to avoid overflow for otherwise finite raw magnitudes.
        max_base = max(base.values())
        base_scale = math.fsum(value / max_base for value in base.values())
        max_gap = max(gaps.values())
        reference = 0.0 if max_gap == 0.0 else max_gap * math.fsum(
            (base[domain] / max_base / base_scale) * (gaps[domain] / max_gap)
            for domain in counts
        )

    factors = {}
    for domain in counts:
        if gap_following:
            ratio = max(gaps[domain], epsilon) / max(reference, epsilon)
            factors[domain] = min(clip_high, max(clip_low, ratio))
        else:
            factors[domain] = 1.0

    unnormalized = {domain: base[domain] * factors[domain] for domain in counts}
    if not all(math.isfinite(value) for value in unnormalized.values()):
        raise ValueError("unnormalized coefficients exceed usable floating-point range")
    normalization = math.fsum(shares[domain] * unnormalized[domain] for domain in counts)
    weights = {domain: value / normalization for domain, value in unnormalized.items()}
    weighted_shares = {domain: shares[domain] * weights[domain] for domain in counts}

    return {
        "weights": weights,
        "token_share": shares,
        "weighted_share": weighted_shares,
        "base_weights": base,
        "raw_mean_abs_gaps": gaps,
        "gap_reference": reference,
        "gap_factors": factors,
        "normalization": normalization,
        "token_share_balancing": token_share_balancing,
        "gap_following": gap_following,
        "gap_only_is_extension": gap_following and not token_share_balancing,
        "zero_gap_rule": "epsilon-floor numerator/reference; all-zero gaps give factors one",
    }
