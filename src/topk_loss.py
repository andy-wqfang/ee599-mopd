"""Memory-bounded top-k OPD scoring and PPO loss for the sequential GPU trainer.

Mechanism reference: Open-MOPD commit 4809a96cf85a869106ff0ff3f37d0a51e12010ae,
workers/actor/{mt_opd,dp_actor}.py and trainer/ppo/core_algos.py.
Candidate IDs are fixed at rollout. Log probabilities always normalize over the
FULL vocabulary; only the detached reward probability weights normalize over k.
The TOP-D option is a reward-smoothing adaptation, not full TOP-D reproduction.
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple

import torch


class CandidateScores(NamedTuple):
    candidate_ids: torch.Tensor
    log_probs: torch.Tensor


def _precision(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.float64 else x.float()


def _project(head: Callable | torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.linear(hidden, head) if isinstance(head, torch.Tensor) else head(hidden)


def _selected_log_probs(logits: torch.Tensor, ids: torch.Tensor, temperature: float) -> torch.Tensor:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    logits = _precision(logits) / temperature
    return logits.gather(-1, ids) - torch.logsumexp(logits, dim=-1, keepdim=True)


@torch.no_grad()
def candidate_log_probs(
    hidden_states: torch.Tensor,
    lm_head: Callable | torch.Tensor,
    candidate_ids: torch.Tensor | None = None,
    *,
    top_k: int = 16,
    position_chunk_size: int = 32,
    temperature: float = 1.0,
) -> CandidateScores:
    """Score aligned prediction hidden states [..., H] in position chunks.

    Pass student IDs to the teacher to score precisely the same candidates.
    Without IDs, select the student's top-k once. Outputs retain leading shape
    and input device. This inference helper intentionally has no autograd graph.
    The caller selects causal positions (prompt_length-1 through length-2),
    including the position predicting a realized EOS and excluding later pads.
    """
    if hidden_states.ndim < 2 or position_chunk_size < 1 or top_k < 1:
        raise ValueError("Need hidden [..., H], positive chunk size and top_k")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    shape = hidden_states.shape[:-1]
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    if flat.shape[0] == 0:
        raise ValueError("No prediction positions")
    if candidate_ids is not None:
        if candidate_ids.shape[:-1] != shape or candidate_ids.dtype != torch.long:
            raise ValueError("candidate_ids must be int64 with matching prediction positions")
        flat_ids = candidate_ids.reshape(flat.shape[0], -1).to(flat.device)
        if flat_ids.shape[-1] == 0:
            raise ValueError("Empty candidate set")
    else:
        flat_ids = None
    all_ids, all_logps = [], []
    for start in range(0, flat.shape[0], position_chunk_size):
        stop = min(start + position_chunk_size, flat.shape[0])
        logits = _project(lm_head, flat[start:stop])
        if logits.ndim != 2 or logits.shape[0] != stop - start:
            raise ValueError("lm_head must return [positions, vocabulary]")
        if flat_ids is None:
            if top_k > logits.shape[-1]:
                raise ValueError("top_k exceeds vocabulary size")
            ids = logits.topk(top_k, dim=-1).indices
        else:
            ids = flat_ids[start:stop]
        all_ids.append(ids)
        all_logps.append(_selected_log_probs(logits, ids, temperature))
        del logits
    return CandidateScores(
        torch.cat(all_ids).reshape(*shape, -1),
        torch.cat(all_logps).reshape(*shape, -1),
    )


def response_mask_from_lengths(lengths: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    """Lengths count actual generated tokens INCLUDING EOS, never padding.

    Use recorded generation lengths: comparing token IDs to pad_token_id would
    incorrectly discard EOS when pad_token_id == eos_token_id.
    """
    if lengths.ndim != 1 or lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("lengths must be a one-dimensional integer tensor")
    if bool((lengths < 0).any()):
        raise ValueError("Negative generation length")
    max_length = int(lengths.max()) if max_length is None and lengths.numel() else (max_length or 0)
    if max_length < 0 or bool((lengths > max_length).any()):
        raise ValueError("max_length is shorter than a completion")
    return torch.arange(max_length, device=lengths.device)[None, :] < lengths[:, None]


def smooth_topd_reward(delta: torch.Tensor, alpha: float | None) -> torch.Tensor:
    """log((1-alpha) + alpha*exp(delta)), stably; alpha=1 is identity.

    alpha is the target-teacher fraction. This is an explicitly TOP-D-inspired
    transformation of Open-MOPD's candidate feedback; it is NOT TOP-D's complete
    frozen proximal-teacher/internal trust-region algorithm.
    """
    if alpha is None or alpha == 1.0:
        return delta
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("topd_alpha must be in [0, 1]")
    if alpha == 0.0:
        return torch.zeros_like(delta)
    return torch.logaddexp(delta + math.log(alpha), torch.full_like(delta, math.log1p(-alpha)))


@torch.no_grad()
def build_candidate_rewards(
    old_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor | None = None,
    *,
    current_log_probs: torch.Tensor | None = None,
    refresh: bool = False,
    topd_alpha: float | None = None,
) -> torch.Tensor:
    """Detached [.., K] feedback, before frozen per-domain loss weighting.

    Refresh changes both the student log-probability gap and candidate softmax
    weights. Teacher scores and candidate IDs stay fixed. The gap-allocation
    statistic should be measured separately from unsmoothed rollout rewards so
    R and TOP-D smoothing do not silently change that allocation rule.
    """
    if old_log_probs.shape != teacher_log_probs.shape or old_log_probs.ndim < 2:
        raise ValueError("old and teacher log probabilities must share [..., K] shape")
    if refresh and (current_log_probs is None or current_log_probs.shape != old_log_probs.shape):
        raise ValueError("Refresh requires aligned current log probabilities")
    student = _precision(current_log_probs if refresh else old_log_probs).detach()
    teacher = teacher_log_probs.detach().to(device=student.device, dtype=student.dtype)
    delta = smooth_topd_reward(teacher - student, topd_alpha)
    rewards = delta * torch.softmax(student, dim=-1)
    if response_mask is not None:
        if response_mask.shape != rewards.shape[:-1]:
            raise ValueError("response_mask does not match prediction positions")
        rewards = rewards.masked_fill(~response_mask.to(student.device).bool().unsqueeze(-1), 0)
    return rewards


@torch.no_grad()
def gap_statistic_from_rewards(rewards: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Source statistic: mean_valid(abs(SUM_candidate(reward))), not sum(abs)."""
    if rewards.shape[:-1] != response_mask.shape:
        raise ValueError("Reward/mask shape mismatch")
    valid = response_mask.to(rewards.device).bool()
    if not bool(valid.any()):
        raise ValueError("Gap statistic requires valid response positions")
    return rewards.sum(dim=-1)[valid].abs().mean()


def _flat_weights(domain_weights: torch.Tensor | float | None, mask: torch.Tensor) -> torch.Tensor:
    if domain_weights is None:
        return torch.ones(mask.numel(), device=mask.device)
    w = torch.as_tensor(domain_weights, device=mask.device).detach()
    if w.ndim == 1 and mask.ndim > 1 and w.shape[0] == mask.shape[0]:
        w = w.reshape(w.shape[0], *([1] * (mask.ndim - 1)))
    try:
        w = torch.broadcast_to(w, mask.shape).reshape(-1)
    except RuntimeError as exc:
        raise ValueError("domain_weights must be scalar, per-response, or per-position") from exc
    if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
        raise ValueError("Domain weights must be finite and nonnegative")
    return w


def topk_ppo_loss(
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    domain_weights: torch.Tensor | float | None = None,
    *,
    refresh: bool = False,
    clip_eps: float = 0.2,
    dual_clip: float | None = 3.0,
    topd_alpha: float | None = None,
    normalizer: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sum candidate PPO losses, divide by global valid response positions.

    `normalizer` permits exact accumulation across responses/microbatches. Set
    it to the entire optimizer batch's valid-token count, never to each chunk's
    count. Domain weights must already be frozen/normalized across that batch.
    The upstream default dual-clip (c=3) is supported; None disables dual clipping.
    Diagnostic fractions below are unweighted, so domain weights do not obscure
    PPO drift/clipping. Candidate log-ratio sums are proxies, not exact KL.
    """
    if current_log_probs.shape != old_log_probs.shape or old_log_probs.shape != teacher_log_probs.shape:
        raise ValueError("Current, old, and teacher candidate shapes must match")
    if current_log_probs.ndim < 2 or response_mask.shape != current_log_probs.shape[:-1]:
        raise ValueError("Expected log probabilities [..., K] and matching mask")
    if not 0 <= clip_eps < 1 or (dual_clip is not None and (not math.isfinite(dual_clip) or dual_clip <= 1)):
        raise ValueError("Invalid PPO clipping settings")
    mask = response_mask.to(current_log_probs.device)
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("Response mask must be binary; keep domain weights separate")
    active = mask.reshape(-1).bool()
    n = int(active.sum())
    if n == 0:
        raise ValueError("Loss requires at least one valid response position")
    denom = float(n if normalizer is None else normalizer)
    if not math.isfinite(denom) or denom <= 0:
        raise ValueError("normalizer must be finite and positive")
    k = current_log_probs.shape[-1]
    current = _precision(current_log_probs.reshape(-1, k)[active])
    old = old_log_probs.detach().reshape(-1, k).to(current.device, dtype=current.dtype)[active]
    teacher = teacher_log_probs.detach().reshape(-1, k).to(current.device, dtype=current.dtype)[active]
    weights = _flat_weights(domain_weights, mask)[active].to(current.dtype)
    raw_advantages = build_candidate_rewards(old, teacher, current_log_probs=current, refresh=refresh, topd_alpha=topd_alpha)
    advantages = raw_advantages * weights[:, None]
    log_ratio = (current - old).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    plain = -advantages * ratio
    clipped = -advantages * ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    maximum = torch.maximum(plain, clipped)
    if dual_clip is not None:
        maximum = torch.where(advantages < 0, torch.minimum(maximum, -advantages * dual_clip), maximum)
    loss = maximum.sum() / denom
    with torch.no_grad():
        # Clip decisions based on unweighted rewards also handle zero-weight domains.
        unweighted_plain = -raw_advantages * ratio
        unweighted_clipped = -raw_advantages * ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
        metrics = {
            "loss": float(loss.detach()), "valid_tokens": float(n),
            "candidate_count": float(n * k),
            "clip_fraction": float((unweighted_clipped > unweighted_plain).float().mean()),
            "ratio_mean": float(ratio.mean()), "ratio_max": float(ratio.max()),
            "candidate_log_ratio_sum_proxy": float(-log_ratio.sum(dim=-1).mean()),
            "reward_mean": float(raw_advantages.sum(dim=-1).mean()),
            "reward_abs_mean": float(raw_advantages.sum(dim=-1).abs().mean()),
            "candidate_reward_abs_mean": float(raw_advantages.abs().mean()),
            "normalizer": denom,
        }
    return loss, metrics


def chunked_topk_ppo_backward(
    hidden_states: torch.Tensor,
    lm_head: Callable | torch.Tensor,
    candidate_ids: torch.Tensor,
    old_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    domain_weights: torch.Tensor | float | None = None,
    *,
    response_positions: torch.Tensor | None = None,
    normalizer: float | torch.Tensor | None = None,
    position_chunk_size: int = 32,
    temperature: float = 1.0,
    refresh: bool = False,
    clip_eps: float = 0.2,
    dual_clip: float | None = 3.0,
    topd_alpha: float | None = None,
) -> dict[str, float]:
    """Backward with one vocabulary-sized position chunk live at a time.

    hidden_states is [..., H] from the real backbone. response_positions are
    flattened indices into its leading dimensions, with one index per mask
    position; omit them when hidden_states is already response-aligned.
    Accumulate head gradients on a detached hidden leaf, then backpropagate
    that leaf's accumulated gradient through the real backbone exactly once.
    Does not zero gradients or step the optimizer. Supports frozen/trainable
    heads. Memory is O(chunk_size*vocab + hidden_size*sequence + sequence*k).
    """
    if not hidden_states.requires_grad:
        raise ValueError("Training hidden_states must retain its backbone autograd graph")
    if position_chunk_size < 1 or hidden_states.ndim < 2:
        raise ValueError("Invalid hidden states or chunk size")
    if candidate_ids.dtype != torch.long or candidate_ids.shape != old_log_probs.shape or old_log_probs.shape != teacher_log_probs.shape:
        raise ValueError("Aligned int64 candidate IDs and old/teacher log probabilities required")
    if response_mask.shape != candidate_ids.shape[:-1]:
        raise ValueError("Candidate/mask shape mismatch")
    device = hidden_states.device
    mask = response_mask.to(device)
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("Response mask must be binary")
    active = mask.reshape(-1).bool().nonzero(as_tuple=False).flatten()
    n = active.numel()
    if n == 0:
        raise ValueError("No valid response positions")
    denom = float(n if normalizer is None else normalizer)
    if not math.isfinite(denom) or denom <= 0:
        raise ValueError("normalizer must be finite and positive")
    hidden_count = hidden_states.numel() // hidden_states.shape[-1]
    if response_positions is None:
        if hidden_count != mask.numel():
            raise ValueError("Supply response_positions for unaligned hidden states")
        positions = torch.arange(mask.numel(), device=device)
    else:
        positions = response_positions.to(device=device, dtype=torch.long).reshape(-1)
        if positions.numel() != mask.numel():
            raise ValueError("One response_position required per response-mask position")
        if bool((positions[active] < 0).any()) or bool((positions[active] >= hidden_count).any()):
            raise ValueError("Response position outside hidden-state sequence")
    k = candidate_ids.shape[-1]
    ids = candidate_ids.detach().reshape(-1, k).to(device)
    old = old_log_probs.detach().reshape(-1, k).to(device)
    teacher = teacher_log_probs.detach().reshape(-1, k).to(device)
    weights = _flat_weights(domain_weights, mask)
    leaf = hidden_states.detach().requires_grad_(True)
    flat_leaf = leaf.reshape(-1, hidden_states.shape[-1])
    totals: dict[str, float] = {}
    summed_metrics = ("clip_fraction", "ratio_mean", "candidate_log_ratio_sum_proxy", "reward_mean", "reward_abs_mean", "candidate_reward_abs_mean")
    total_loss, max_ratio = 0.0, 0.0
    for start in range(0, n, position_chunk_size):
        rows = active[start:start + position_chunk_size]
        selected = flat_leaf.index_select(0, positions[rows])
        logits = _project(lm_head, selected)
        current = _selected_log_probs(logits, ids[rows], temperature)
        loss, metrics = topk_ppo_loss(
            current, old[rows], teacher[rows], torch.ones(rows.numel(), device=device, dtype=torch.bool), weights[rows],
            normalizer=denom, refresh=refresh, clip_eps=clip_eps, dual_clip=dual_clip, topd_alpha=topd_alpha,
        )
        loss.backward()
        total_loss += metrics["loss"]
        max_ratio = max(max_ratio, metrics["ratio_max"])
        for name in summed_metrics:
            totals[name] = totals.get(name, 0.0) + metrics[name] * rows.numel()
        del selected, logits, current, loss
    if leaf.grad is None:
        raise RuntimeError("lm_head produced no hidden-state gradient")
    hidden_states.backward(leaf.grad)
    return {
        **{name: value / n for name, value in totals.items()},
        "loss": total_loss, "valid_tokens": float(n), "candidate_count": float(n * k),
        "normalizer": denom, "ratio_max": max_ratio,
    }
