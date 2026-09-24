"""Single-sequence packing: state once + all questions/options as markers.

Layout: [CLS] state [SEP] Q1 [M] [M] ... Q2 [M] [M] ... [SEP]
"""
from __future__ import annotations

from .validate import assert_packed_row, ValidationError


def pack_row(tokenizer, state: str, questions: list[dict],
             max_len: int = 1024, head_budget: int = 256,
             max_markers: int = 64) -> dict:
    """Pack one decision row. questions: [{key, type, instructions, criteria?}]."""
    state_ids = tokenizer(state, add_special_tokens=False)["input_ids"]
    # Budget: reserve space for markers and [SEP]
    marker_budget = min(max_markers * 2, max_len // 4)
    state_ids = state_ids[:max_len - marker_budget - 3]
    ids = [tokenizer.cls_token_id] + state_ids + [tokenizer.sep_token_id]
    pos, grp, meta = [], [], {"dropped": []}

    for gi, q in enumerate(questions):
        ins = tokenizer(q["instructions"], add_special_tokens=False)["input_ids"]
        ids += ins
        # Handle missing criteria
        crits = q.get("criteria")
        if crits is None:
            if q["type"] == "noul":
                crits = ["no", "yes"]
            else:
                crits = []
        elif isinstance(crits, dict):
            crits = list(crits.values())
        else:
            crits = list(crits)
        if not crits:
            continue
        if len(crits) * 8 > head_budget:
            keep = sorted(range(len(crits)),
                          key=lambda i: len(str(crits[i])))[:max(2, head_budget // 8)]
            meta["dropped"].append({"q": q["key"], "n": len(crits) - len(keep)})
            crits = [crits[i] for i in sorted(keep)]
        for c in crits:
            cids = tokenizer(str(c)[:64], add_special_tokens=False)["input_ids"]
            ids += cids
            if len(ids) >= max_len - 1:
                break
            ids.append(tokenizer.mask_token_id)
            pos.append(len(ids) - 1)
            grp.append(gi)
        if len(ids) >= max_len - 1:
            break
        ids.append(tokenizer.sep_token_id)

    # Truncate to max_len
    ids = ids[:max_len]

    # Remove markers beyond truncation
    valid = [(p, g) for p, g in zip(pos, grp) if p < len(ids)]
    pos = [p for p, _ in valid]
    grp = [g for _, g in valid]

    if len(pos) > max_markers:
        meta["dropped"].append({"q": "overflow", "n": len(pos) - max_markers})
        pos = pos[:max_markers]
        grp = grp[:max_markers]

    attn = [1] * len(ids)
    pad = max_len - len(ids)

    packed = {"input_ids": ids + [tokenizer.pad_token_id] * pad,
              "attention_mask": attn + [0] * pad,
              "marker_pos": (pos + [0] * (max_markers - len(pos)))[:max_markers],
              "marker_mask": ([1] * len(pos) + [0] * max_markers)[:max_markers],
              "marker_group": (grp + [0] * (max_markers - len(grp)))[:max_markers],
              "meta": meta}

    if len(pos) > 0:
        assert_packed_row(packed, max_len)

    return packed
