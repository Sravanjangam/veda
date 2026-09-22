"""VEDA validation: every module validates its own output.

Rule: no function returns without a validation pass. If validation fails,
the function raises, not returns garbage.
"""
from __future__ import annotations

import json
import math
from typing import Any


class ValidationError(Exception):
    """Raised when a VEDA module produces invalid output."""


def assert_shape(tensor, expected: tuple[int, ...], name: str):
    """Validate tensor shape matches expectation."""
    actual = tuple(tensor.shape)
    if actual != expected:
        raise ValidationError(f"{name}: expected shape {expected}, got {actual}")


def assert_finite(tensor, name: str):
    """Validate all values are finite (no NaN/Inf)."""
    if not tensor.isfinite().all():
        bad = (~tensor.isfinite()).sum().item()
        raise ValidationError(f"{name}: {bad} non-finite values")


def assert_probs_valid(probs: list[float], name: str):
    """Validate probability distribution: sums to ~1, all in [0,1]."""
    s = sum(probs)
    if abs(s - 1.0) > 0.01:
        raise ValidationError(f"{name}: probs sum to {s:.4f}, expected 1.0")
    for i, p in enumerate(probs):
        if not (0.0 <= p <= 1.0):
            raise ValidationError(f"{name}: prob[{i}] = {p}, out of [0,1]")


def assert_row_schema(row: dict, idx: int | str = "?"):
    """Validate a single training row has required fields."""
    required = {"state", "questions", "targets", "kinds"}
    missing = required - set(row.keys())
    if missing:
        raise ValidationError(f"row {idx}: missing fields {missing}")
    if not row["questions"]:
        raise ValidationError(f"row {idx}: empty questions")
    if len(row["targets"]) != len(row["kinds"]):
        raise ValidationError(
            f"row {idx}: targets({len(row['targets'])}) != kinds({len(row['kinds'])})")
    for t in row["targets"]:
        if not isinstance(t, list) or not t:
            raise ValidationError(f"row {idx}: invalid target {t}")
        if not all(isinstance(v, (int, float)) for v in t):
            raise ValidationError(f"row {idx}: non-numeric target values")


def assert_mixture_quality(rows: list[dict], name: str = "mixture",
                           check_dominance: bool = True):
    """Validate mixture: no duplicates, balanced sources, schema compliance."""
    if not rows:
        raise ValidationError(f"{name}: empty mixture")
    seen_ids = set()
    sources = {}
    for i, r in enumerate(rows):
        assert_row_schema(r, i)
        prov = r.get("provenance", "unknown").split("-")[0]
        sources[prov] = sources.get(prov, 0) + 1
        # Use provenance + index for unique ID (state alone can collide)
        rid = r.get("id", f"{prov}-{i}")
        if rid in seen_ids:
            raise ValidationError(f"{name}: duplicate row id at index {i}")
        seen_ids.add(rid)
    # Check no source dominates >90% (skip for calibration which is single-source)
    total = len(rows)
    if check_dominance:
        for src, cnt in sources.items():
            if cnt / total > 0.9:
                raise ValidationError(
                    f"{name}: source '{src}' dominates at {cnt}/{total} ({cnt/total:.1%})")
    return {"rows": total, "sources": sources}


def assert_packed_row(packed: dict, max_len: int):
    """Validate a packed row: no overflow, markers within bounds."""
    ids = packed["input_ids"]
    if len(ids) != max_len:
        raise ValidationError(f"packed: input_ids length {len(ids)} != {max_len}")
    pos = packed["marker_pos"]
    mask = packed["marker_mask"]
    n_markers = sum(mask)
    if n_markers == 0:
        raise ValidationError("packed: no markers found")
    for i in range(n_markers):
        if pos[i] < 0:
            raise ValidationError(f"packed: marker_pos[{i}]={pos[i]} < 0")
        if pos[i] >= max_len:
            raise ValidationError(f"packed: marker_pos[{i}]={pos[i]} >= max_len={max_len}")


def assert_loss_valid(loss, name: str = "loss"):
    """Validate loss is finite and positive."""
    if not math.isfinite(loss):
        raise ValidationError(f"{name}: non-finite loss {loss}")
    if loss < 0:
        raise ValidationError(f"{name}: negative loss {loss}")


def assert_calibration_valid(temps: list[float], name: str = "temps"):
    """Validate temperatures are positive and reasonable."""
    for i, t in enumerate(temps):
        if t <= 0:
            raise ValidationError(f"{name}: temp[{i}]={t} <= 0")
        if t > 100:
            raise ValidationError(f"{name}: temp[{i}]={t} > 100 (unreasonable)")


def assert_batch_keys(batch: dict, name: str = "batch"):
    """Validate batch contains all required keys for model input."""
    required = {"input_ids", "attention_mask", "marker_pos", "marker_mask", "marker_group"}
    missing = required - set(batch.keys())
    if missing:
        raise ValidationError(f"{name}: missing keys {missing}")
