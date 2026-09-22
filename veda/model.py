"""VEDA parallel decision core: one forward pass, all decisions.

Unlike LYNX (one sequence per question, state repeated Q times) and EAGLE
(one prompt per candidate), VEDA packs state + every question + every option
into a SINGLE sequence with [MASK] markers. One encoder pass yields all
marker states; per-slot softmax produces every distribution in parallel.
Cost: O(S + slots) tokens instead of O(slots * S).
"""
from __future__ import annotations

import torch
from torch import nn

from .validate import assert_shape, assert_finite, assert_probs_valid, ValidationError


class ParallelDecisionModel(nn.Module):
    """Shared-encoder parallel decision model.

    Args:
        encoder: any bidirectional HF encoder (ModernBERT-base target).
        hidden: encoder hidden size. abstain: learn abstain/escalate logit.
    """

    def __init__(self, encoder: nn.Module, hidden: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.temp_head = nn.Sequential(
            nn.Linear(hidden, hidden // 4), nn.GELU(), nn.Linear(hidden // 4, 1),
        )
        self.abstain_head = nn.Linear(hidden, 1)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                marker_pos: torch.Tensor,
                marker_mask: torch.Tensor,
                marker_group: torch.Tensor) -> dict[str, torch.Tensor]:
        """One pass -> scores, temperatures, abstain logits per marker slot."""
        h = self.encoder(input_ids=input_ids,
                         attention_mask=attention_mask).last_hidden_state
        b, _, d = h.shape
        m = marker_pos.shape[1]
        slot = h[torch.arange(b)[:, None], marker_pos.clamp(min=0)] * marker_mask[..., None].float()
        scores = self.head(slot).squeeze(-1)
        temps = torch.nn.functional.softplus(self.temp_head(slot).squeeze(-1)) + 0.05
        abstain = self.abstain_head(slot).squeeze(-1)

        # Validate shapes
        assert_shape(scores, (b, m), "scores")
        assert_shape(temps, (b, m), "temps")
        assert_shape(abstain, (b, m), "abstain")
        assert_finite(scores, "scores")
        assert_finite(temps, "temps")

        return {"scores": scores, "temps": temps, "abstain": abstain,
                "groups": marker_group}

    @staticmethod
    def decide(scores: torch.Tensor, temps: torch.Tensor,
               groups: torch.Tensor) -> list[dict]:
        """Group slots per question -> temperature-scaled distributions."""
        out = []
        for g in sorted(set(groups.tolist())):
            idx = [i for i, gg in enumerate(groups.tolist()) if gg == g]
            z = scores[idx] / temps[idx].clamp(min=0.05)
            p = torch.softmax(z, dim=0)
            probs = p.tolist()
            # Validate each distribution
            assert_probs_valid(probs, f"group {g}")
            out.append({"options": idx, "probs": probs,
                        "choice": idx[int(p.argmax())],
                        "confidence": float(p.max())})
        return out
