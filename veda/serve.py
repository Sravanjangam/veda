"""Batched parallel serve: many rows, one pass each, timed."""
from __future__ import annotations

import time

import torch

from .validate import assert_finite, assert_probs_valid, ValidationError


@torch.no_grad()
def predict_batch(model, batch: dict) -> tuple[list, dict]:
    t0 = time.perf_counter()
    out = model(batch["input_ids"], batch["attention_mask"],
                batch["marker_pos"], batch["marker_mask"], batch["marker_group"])
    # Validate encoder output
    assert_finite(out["scores"], "serve scores")
    assert_finite(out["temps"], "serve temps")

    all_dec = []
    for b in range(out["scores"].shape[0]):
        mask = batch["marker_mask"][b].bool()
        dec = model.decide(out["scores"][b][mask], out["temps"][b][mask],
                           out["groups"][b][mask])
        # Validate each decision
        for d in dec:
            assert_probs_valid(d["probs"], f"serve row {b}")
        all_dec.append(dec)

    dt = (time.perf_counter() - t0) * 1000
    stats = {"ms_total": dt, "ms_per_row": dt / max(1, out["scores"].shape[0]),
             "output_tokens": 0}
    return all_dec, stats
