"""RLCD training: soft-CE on teacher distributions + proper-score rewards.

Loss = softCE(p, teacher) + Brier(p, teacher) + RPS(ordinal)
       + KL(p || prev_ckpt) [trust region]
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .validate import assert_loss_valid


def soft_ce(p: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Soft cross-entropy with teacher distributions."""
    assert p.shape == teacher.shape, f"shape mismatch: {p.shape} vs {teacher.shape}"
    return -(teacher * (p.clamp_min(1e-8).log())).sum(-1).mean()


def brier(p: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Brier score (proper scoring rule)."""
    assert p.shape == teacher.shape, f"shape mismatch: {p.shape} vs {teacher.shape}"
    return ((p - teacher) ** 2).sum(-1).mean()


def rps(p: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Ranked probability score for ordinal (cumulative) distributions."""
    assert p.shape == teacher.shape, f"shape mismatch: {p.shape} vs {teacher.shape}"
    return ((p.cumsum(-1) - teacher.cumsum(-1)) ** 2).sum(-1).mean()


def rlcd_loss(model_out: dict, targets: list[torch.Tensor],
              kinds: list[str], prev_probs: list[torch.Tensor] | None = None,
              w_brier: float = 1.0, w_rps: float = 1.0,
              w_trust: float = 0.01) -> torch.Tensor:
    """Combined RLCD loss: soft-CE + Brier + RPS + KL trust region."""
    total = torch.tensor(0.0)
    for i, (t, k) in enumerate(zip(targets, kinds)):
        p = model_out["probs"][i]
        total = total + soft_ce(p, t) + w_brier * brier(p, t)
        if k == "score":
            total = total + w_rps * rps(p, t)
        if prev_probs is not None:
            total = total + w_trust * F.kl_div(p.clamp_min(1e-8).log(),
                                               prev_probs[i], reduction="batchmean")
    loss = total / max(1, len(targets))
    assert_loss_valid(loss.item(), "rlcd_loss")
    return loss


def reinforce_update(scores: torch.Tensor, rewards: torch.Tensor) -> torch.Tensor:
    """REINFORCE with group-mean baseline over sampled option noise."""
    assert scores.shape == rewards.shape, f"shape mismatch: {scores.shape} vs {rewards.shape}"
    baseline = rewards.mean()
    adv = rewards - baseline
    logp = torch.log_softmax(scores, dim=-1)
    loss = -(adv.detach() * logp).mean()
    assert_loss_valid(loss.item(), "reinforce")
    return loss
