"""VEDA parallel decision core: one forward pass, all decisions.

Unlike Laya (one sequence per question, state repeated Q times) and OpenJev
(one prompt per candidate), VEDA packs state + every question + every option
into a SINGLE sequence with [MASK] markers. One encoder pass yields all
marker states; per-slot softmax produces every distribution in parallel.
Cost: O(S + slots) tokens instead of O(slots * S).
"""
from __future__ import annotations

import torch
from torch import nn


class ParallelDecisionModel(nn.Module):
    """Shared-encoder parallel decision model.

    Args:
        encoder: any bidirectional HF encoder (ModernBERT-base target).
        hidden: encoder hidden size. abstain: learn abstain/escalate logit.
    """

    def __init__(self, encoder: nn.Module, hidden: int) -> None:
        super().__init__()
        self.encoder = encoder
        # 2-layer decision head (kept while the encoder shrinks).
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # Learned calibration: per-slot temperature + abstain logit.
        self.temp_head = nn.Sequential(
            nn.Linear(hidden, hidden // 4), nn.GELU(), nn.Linear(hidden // 4, 1),
        )
        self.abstain_head = nn.Linear(hidden, 1)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                marker_pos: torch.Tensor,
                marker_mask: torch.Tensor,
                marker_group: torch.Tensor) -> dict[str, torch.Tensor]:
        """One pass -> scores, temperatures, abstain logits per marker slot.

        marker_group: int group id per slot (slots sharing a group form one
        question's option set, softmaxed together).
        """
        h = self.encoder(input_ids=input_ids,
                         attention_mask=attention_mask).last_hidden_state
        b, _, d = h.shape
        m = marker_pos.shape[1]
        slot = h[torch.arange(b)[:, None], marker_pos.clamp(min=0)] * marker_mask[..., None].float()
        scores = self.head(slot).squeeze(-1)
        temps = torch.nn.functional.softplus(self.temp_head(slot).squeeze(-1)) + 0.05
        abstain = self.abstain_head(slot).squeeze(-1)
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
            out.append({"options": idx, "probs": p.tolist(),
                        "choice": idx[int(p.argmax())],
                        "confidence": float(p.max())})
        return out
