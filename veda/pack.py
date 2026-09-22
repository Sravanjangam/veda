"""Single-sequence packing: state once + all questions/options as markers.

Layout per row: [CLS] state tokens [SEP] Q1-instr [M] opt1 [M] opt2 ... [SEP]
Q2-instr ... . marker_pos points at each [M]; marker_group ids the question.
"""
from __future__ import annotations

from .validate import assert_packed_row, ValidationError

MASK = "[MASK]"


def pack_row(tokenizer, state: str, questions: list[dict],
             max_len: int = 1024, head_budget: int = 256,
             max_markers: int = 64) -> dict:
    """Pack one decision row. questions: [{key, type, instructions, criteria}].

    Returns input_ids, attention_mask, marker_pos, marker_mask, marker_group.
    """
    state_ids = tokenizer(state, add_special_tokens=False)["input_ids"]
    ids = [tokenizer.cls_token_id] + state_ids + [tokenizer.sep_token_id]
    pos, grp, meta = [], [], {"dropped": []}
    for gi, q in enumerate(questions):
        ins = tokenizer(q["instructions"], add_special_tokens=False)["input_ids"]
        ids += ins
        crits = (list(q["criteria"].values()) if isinstance(q["criteria"], dict)
                 else list(q["criteria"]))
        if len(crits) * 8 > head_budget:
            keep = sorted(range(len(crits)),
                          key=lambda i: len(crits[i]))[:max(2, head_budget // 8)]
            meta["dropped"].append({"q": q["key"],
                                    "n": len(crits) - len(keep)})
            crits = [crits[i] for i in sorted(keep)]
        for c in crits:
            cids = tokenizer(str(c)[:64], add_special_tokens=False)["input_ids"]
            ids += cids
            pos.append(len(ids))
            ids.append(tokenizer.mask_token_id)
            grp.append(gi)
        ids.append(tokenizer.sep_token_id)

    # Truncate and update markers to only include positions within max_len
    if len(ids) > max_len:
        # Filter markers that fall within truncated region
        valid_pos = [(p, g) for p, g in zip(pos, grp) if p < max_len]
        pos = [p for p, _ in valid_pos]
        grp = [g for _, g in valid_pos]
        ids = ids[:max_len]

    # Enforce marker limit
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

    # Validate before returning
    assert_packed_row(packed, max_len)

    return packed
