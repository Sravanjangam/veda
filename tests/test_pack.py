"""Tests for pack_row: head-budget truncation, marker overflow, truncation
cleanup, and the noul default-criteria path.

These are the branches pack_row takes silently. A dropped option or an
out-of-range marker position shows up as a wrong probability at training
time, not as an exception, so they are worth pinning down.

No transformers/torch needed -- a char-level stub tokenizer stands in.
"""
from veda.pack import pack_row


class CharTokenizer:
    """Minimal deterministic char-level tokenizer with the special ids
    pack_row relies on. One id per character, so positions in the packed
    sequence map back to characters in the source text."""

    cls_token_id = 1
    sep_token_id = 2
    mask_token_id = 3
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + (ord(c) % 500) for c in text]}


def q(key, criteria, qtype="choice"):
    return {"key": key, "type": qtype, "instructions": f"question {key}",
            "criteria": criteria}


def test_basic_pack_shapes():
    """Two questions x three criteria -> six markers in two groups."""
    packed = pack_row(CharTokenizer(), "the red state",
                      [q("a", ["red", "blue", "opt"]), q("b", ["opt", "the"])],
                      max_len=128)
    assert len(packed["input_ids"]) == 128
    assert len(packed["attention_mask"]) == 128
    assert sum(packed["marker_mask"]) == 5
    assert packed["marker_group"][:5] == [0, 0, 0, 1, 1]
    assert packed["meta"]["dropped"] == []
    # padding is inert
    assert sum(packed["attention_mask"]) == len(
        [i for i, a in zip(packed["input_ids"], packed["attention_mask"]) if a])
    for p in packed["marker_pos"][:5]:
        assert packed["input_ids"][p] == CharTokenizer.mask_token_id


def contains(seq, sub):
    """True if sub appears as a contiguous run inside seq."""
    n = len(sub)
    return any(seq[i:i + n] == sub for i in range(len(seq) - n + 1))


def test_head_budget_keeps_shortest_and_records_drops():
    """Over-budget questions keep the shortest criteria and report the loss.

    head_budget=32 admits 4 options at the 8-token-per-option estimate,
    so a 10-option question silently loses 6 of them -- and it keeps the
    SHORT ones, which is a policy no caller can see.
    """
    tok = CharTokenizer()
    # deliberately ordered longest-first so "keep the first 4" is visibly wrong
    crits = ["criterion %02d %s" % (i, "pad " * (10 - i)) for i in range(10)]
    crits.sort(key=len)
    crits.reverse()
    packed = pack_row(tok, "state", [q("a", crits)], max_len=1024,
                      head_budget=32)
    assert sum(packed["marker_mask"]) == 4
    assert packed["meta"]["dropped"] == [{"q": "a", "n": 6}]

    ids = packed["input_ids"]
    shortest = sorted(crits, key=len)[:4]
    longest = sorted(crits, key=len)[-4:]
    for c in shortest:
        assert contains(ids, tok(c)["input_ids"]), f"dropped a short option: {c!r}"
    for c in longest:
        assert not contains(ids, tok(c)["input_ids"]), f"kept a long option: {c!r}"


def test_head_budget_never_keeps_fewer_than_two():
    """A pathologically small budget still leaves 2 options, so the softmax
    has something to choose between."""
    packed = pack_row(CharTokenizer(), "state",
                      [q("a", ["one", "two", "three", "four"])],
                      max_len=512, head_budget=8)
    assert sum(packed["marker_mask"]) == 2
    assert packed["meta"]["dropped"] == [{"q": "a", "n": 2}]


def test_marker_overflow_is_clipped_and_recorded():
    """More options than max_markers: clip the tail, record the overflow."""
    packed = pack_row(CharTokenizer(), "state",
                      [q("a", [f"opt{i}" for i in range(8)])],
                      max_len=512, max_markers=3)
    assert sum(packed["marker_mask"]) == 3
    assert len(packed["marker_pos"]) == 3
    assert {"q": "overflow", "n": 5} in packed["meta"]["dropped"]


def test_noul_defaults_to_no_yes():
    """A noul question with no criteria packs as the two-way [no, yes] pair."""
    tok = CharTokenizer()
    packed = pack_row(tok, "state", [q("a", None, qtype="noul")], max_len=128)
    assert sum(packed["marker_mask"]) == 2
    ids = packed["input_ids"][:sum(packed["attention_mask"])]
    assert contains(ids, tok("no")["input_ids"])
    assert contains(ids, tok("yes")["input_ids"])


def test_empty_criteria_question_contributes_no_markers():
    """A choice question with an empty criteria list is skipped, not packed
    with zero markers (which would break the softmax)."""
    packed = pack_row(CharTokenizer(), "state",
                      [q("a", []), q("b", ["only"])], max_len=128)
    assert sum(packed["marker_mask"]) == 1
    assert packed["marker_group"][0] == 1


def test_long_state_respects_max_len():
    """A state far longer than the budget is truncated, and every marker
    still points inside the sequence."""
    packed = pack_row(CharTokenizer(), "state " * 400,
                      [q("a", ["opt1", "opt2"])], max_len=64)
    assert len(packed["input_ids"]) == 64
    n = sum(packed["marker_mask"])
    assert n > 0
    for p in packed["marker_pos"][:n]:
        assert 0 <= p < 64


def test_group_ids_are_preserved_across_questions():
    """marker_group must stay aligned with marker_pos after any clipping."""
    packed = pack_row(CharTokenizer(), "state",
                      [q("a", ["x1", "x2"]), q("b", ["y1"]),
                       q("c", ["z1", "z2", "z3"])],
                      max_len=256, max_markers=6)
    n = sum(packed["marker_mask"])
    assert list(packed["marker_group"][:n]) == [0, 0, 1, 2, 2, 2]