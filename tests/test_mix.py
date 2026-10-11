"""Tests for the position-bias fix and the dedupe key.

shuffle_row_options is the headline fix of v12 (v11's mixture had 55.3% of
golds at position 0). A shuffle that permutes the criteria but not the
targets in lockstep would silently train the model to always predict the
first option, so alignment is the property worth pinning.

No torch/transformers needed.
"""
import random

from veda.mix import _row_key, shuffle_row_options


def dict_row():
    return {
        "state": "the state",
        "questions": [{"key": "a", "type": "choice", "instructions": "pick one",
                       "criteria": {"k0": "alpha", "k1": "beta", "k2": "gamma"}}],
        "targets": [[0.1, 0.5, 0.4]],
        "kinds": ["choice"],
        "provenance": "test",
    }


def list_row():
    return {
        "state": "the state",
        "questions": [{"key": "a", "type": "score", "instructions": "rate it",
                       "criteria": ["alpha", "beta", "gamma"]}],
        "targets": [[0.1, 0.5, 0.4]],
        "kinds": ["score"],
        "provenance": "test",
    }


def test_dict_criteria_keep_targets_aligned():
    """After a shuffle, each option still carries its own original target."""
    row = dict_row()
    before = {k: v for k, v in row["questions"][0]["criteria"].items()}
    tgt_before = list(row["targets"][0])
    shuffle_row_options(row, random.Random(0))
    after = row["questions"][0]["criteria"]
    tgt_after = row["targets"][0]
    assert list(after.keys()) != list(before.keys()), "shuffle did nothing"
    assert set(after) == set(before)
    assert len(tgt_after) == len(after)
    for i, (k, v) in enumerate(after.items()):
        assert v == before[k]
        assert abs(tgt_after[i] - tgt_before[list(before).index(k)]) < 1e-9


def test_list_criteria_keep_targets_aligned():
    row = list_row()
    crit_before = list(row["questions"][0]["criteria"])
    tgt_before = list(row["targets"][0])
    shuffle_row_options(row, random.Random(0))
    crit_after = row["questions"][0]["criteria"]
    tgt_after = row["targets"][0]
    assert sorted(crit_after) == sorted(crit_before)
    assert crit_after != crit_before, "shuffle did nothing"
    for c, t in zip(crit_after, tgt_after):
        assert abs(t - tgt_before[crit_before.index(c)]) < 1e-9


def test_shuffle_is_reproducible_for_a_seed():
    """Same seed -> same permutation. Without this the mixture is not
    rebuildable and two training runs are not comparable."""
    a, b = dict_row(), dict_row()
    shuffle_row_options(a, random.Random(7))
    shuffle_row_options(b, random.Random(7))
    assert a["questions"][0]["criteria"] == b["questions"][0]["criteria"]
    assert a["targets"] == b["targets"]


def test_shuffle_moves_gold_off_position_zero():
    """Over many seeds the gold target must not stay pinned at index 0."""
    gold_at_zero = 0
    trials = 40
    for s in range(trials):
        row = dict_row()
        row["targets"] = [[0.01, 0.98, 0.01]]  # gold on "k1"
        shuffle_row_options(row, random.Random(s))
        assert max(row["targets"][0]) == 0.98
        if row["targets"][0].index(0.98) == 0:
            gold_at_zero += 1
    # one slot in three: expect ~13 of 40, allow a wide band
    assert 3 <= gold_at_zero <= trials - 3


def test_question_without_criteria_is_untouched():
    """noul rows have no criteria; pack_row defaults them to [no, yes]."""
    row = {"state": "s", "targets": [[0.3, 0.7]],
           "questions": [{"key": "a", "type": "noul",
                          "instructions": "is it true?"}]}
    out = shuffle_row_options(row, random.Random(3))
    assert out["targets"] == [[0.3, 0.7]]
    assert "criteria" not in out["questions"][0]


def test_shuffle_preserves_dedupe_key():
    """The leakage guard keys on (state, question), so a row must keep its
    key across a shuffle -- otherwise the cal/train leakage filter lets
    duplicates through and calibration is measured on trained-on rows."""
    row = dict_row()
    before = _row_key(row["state"], row["questions"])
    for s in range(5):
        shuffle_row_options(row, random.Random(s))
        assert _row_key(row["state"], row["questions"]) == before


def test_row_key_ignores_question_and_key_order():
    """Same state + same question set in any order is the same row."""
    a = [{"key": "a", "instructions": "pick one", "criteria": {"k0": "a", "k1": "b"}},
         {"key": "b", "instructions": "pick two", "criteria": {"j0": "c", "j1": "d"}}]
    b = [{"key": "b", "instructions": "pick two", "criteria": {"j1": "d", "j0": "c"}},
         {"key": "a", "instructions": "pick one", "criteria": {"k1": "b", "k0": "a"}}]
    assert _row_key("s", a) == _row_key("s", b)


def test_row_key_separates_different_states_and_questions():
    a = [{"key": "a", "instructions": "pick one"}]
    b = [{"key": "a", "instructions": "pick something else"}]
    assert _row_key("s1", a) != _row_key("s2", a)
    assert _row_key("s", a) != _row_key("s", b)
    assert len(_row_key("s", a)) == 16


def test_row_key_canonicalizes_dict_state():
    """A dict state keyed differently must dedupe against its twin, so
    json key order cannot smuggle a duplicate into the mixture."""
    assert _row_key({"b": 2, "a": 1}, [{"key": "a", "instructions": "q"}]) == \
        _row_key({"a": 1, "b": 2}, [{"key": "a", "instructions": "q"}])