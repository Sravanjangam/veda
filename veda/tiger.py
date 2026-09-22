"""TIGER integration: CUA-S1 decision model + Cua Driver bridge.

CUA-S1 (706K params) is a small System 1 option-scorer for GUI forms.
VEDA's ParallelDecisionModel can learn from its AttentionHead pattern and
distill its weights as a teacher signal.

Integration points:
- TIGER S1 weights -> distillation teacher for VEDA's head
- Cua Driver element picking -> VEDA's grounding pointer
- Cua Bench trajectories -> VEDA eval harness
"""
from __future__ import annotations

import json
from pathlib import Path


def load_tiger_config(path: Path) -> dict:
    """Load TIGER S1 config to extract architecture details."""
    return json.loads((path / "cua-s1-forms.json").read_text())


def tiger_attention_head_pattern(config: dict) -> str:
    """Summarize the AttentionHead pattern for VEDA's head design.

    TIGER pattern: option as query against context tokens ->
    attended context vector -> dot product -> one logit per option.
    VEDA extends this: multiple questions packed in one sequence,
    marker [MASK] pooling replaces per-option attention.
    """
    return (
        "TIGER: option_query · context_attention → single_logit\n"
        "VEDA: marker_query · state_attention → per-slot_scores\n"
        "Key insight: TIGER processes options independently; VEDA packs\n"
        "all options from all questions into one sequence with markers."
    )


# Distillation teacher: extract TIGER's option scoring as soft labels
# for VEDA's parallel head. When TIGER and VEDA see the same options,
# TIGER's probabilities become teacher targets via KL divergence.
TIGER_TEACHER_CONFIG = {
    "name": "tiger-s1-forms",
    "params": 706048,
    "arch": "byte-embedding + 2-layer Transformer (128d, 4 heads)",
    "head": "AttentionHead: option_query · context_attention → logit",
    "license": "MIT",
    "use": "distillation teacher + Cua Driver integration target",
}
