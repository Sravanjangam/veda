"""Batched parallel serve: many rows, one pass each, timed."""
from __future__ import annotations

import time

import torch


@torch.no_grad()
def predict_batch(model, batch: dict) -> tuple[list, dict]:
    t0 = time.perf_counter()
    out = model(batch["input_ids"], batch["attention_mask"],
                batch["marker_pos"], batch["marker_mask"], batch["marker_group"])
    all_dec = []
    for b in range(out["scores"].shape[0]):
        all_dec.append(model.decide(out["scores"][b][batch["marker_mask"][b].bool()],
                                    out["temps"][b][batch["marker_mask"][b].bool()],
                                    out["groups"][b][batch["marker_mask"][b].bool()]))
    dt = (time.perf_counter() - t0) * 1000
    return all_dec, {"ms_total": dt, "ms_per_row": dt / max(1, out["scores"].shape[0]),
                     "output_tokens": 0}
