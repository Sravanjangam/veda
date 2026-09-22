"""Single-sequence packing: state once + all questions/options as markers.

Layout per row: [CLS] state tokens [SEP] Q1-instr [M] opt1 [M] opt2 ... [SEP]
Q2-instr ... . marker_pos points at each [M]; marker_group ids the question.
Hill-climbing detail: options that overflow max_len are shortlisted (by
character length, stable) so the row never silently truncates meaningfully.
"""
from __future__ import annotations

from .validate import assert_packed_row, ValidationError

MASK = "[MASK]"


def pack_row(tokenizer, state: str, questions: list[dict],
             max_len: int = 1024, head_budget: int = 256) -> dict:
    """Pack one decision row. questions: [{key, type, instructions, criteria}].

    Returns input_ids, attention_mask, marker_pos, marker_mask, marker_group,
    plus meta (dropped options, if any, for shortlist training).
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
    if len(ids) > max_len:
        ids = ids[:max_len]
    attn = [1] * len(ids)
    pad = max_len - len(ids)

    packed = {"input_ids": ids + [tokenizer.pad_token_id] * pad,
              "attention_mask": attn + [0] * pad,
              "marker_pos": (pos + [0] * (64 - len(pos)))[:64],
              "marker_mask": ([1] * len(pos) + [0] * 64)[:64],
              "marker_group": (grp + [0] * (64 - len(grp)))[:64],
              "meta": meta}

    # Validate before returning
    try:
        assert_packed_row(packed, max_len)
    except ValidationError as e:
        raise ValidationError(f"pack_row failed: {e}")

    return packed
