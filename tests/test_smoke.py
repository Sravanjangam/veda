"""CPU smoke: random tiny encoder, no downloads. Verifies shapes, one-pass
parallel decisions, loss math, TITAN converter, and validation gates."""
import json
import tempfile
from pathlib import Path

import torch
from transformers import BertConfig, BertModel

from veda.data import ours_to_targets, titan_to_rows
from veda.model import ParallelDecisionModel
from veda.pack import pack_row
from veda.serve import predict_batch
from veda.train import brier, rlcd_loss
from veda.validate import (ValidationError, assert_mixture_quality,
                           assert_probs_valid, assert_row_schema,
                           assert_batch_keys)


class T:
    def __init__(self):
        self.vocab, self.hidden = 128, 32

    def tok(self):
        from transformers import BertTokenizerFast
        from tokenizers import Tokenizer, models, pre_tokenizers
        tok = Tokenizer(models.WordLevel({"[PAD]": 0, "[CLS]": 1, "[SEP]": 2,
                                          "[MASK]": 3, "[UNK]": 4}, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        t = BertTokenizerFast(tokenizer_object=tok)
        t.add_tokens(["state", "opt", "pick", "the", "red", "blue", "q?"])
        return t


def test_parallel_forward():
    t = T().tok()
    enc = BertModel(BertConfig(vocab_size=200, hidden_size=32,
                               num_hidden_layers=2, num_attention_heads=2,
                               intermediate_size=64))
    m = ParallelDecisionModel(enc, 32)
    qs = [{"key": "c", "type": "choice", "instructions": "pick q?",
           "criteria": {"red": "red opt", "blue": "blue opt"}},
          {"key": "ok", "type": "choice", "instructions": "is ok?",
           "criteria": {"no": "no", "yes": "yes"}}]
    row = pack_row(t, "state opt", qs, max_len=64)
    b = {k: torch.tensor([v]) if not isinstance(v, dict) else v for k, v in row.items()
         if k != "meta"}
    assert_batch_keys(b, "test")
    out = m(b["input_ids"], b["attention_mask"], b["marker_pos"],
            b["marker_mask"], b["marker_group"])
    assert out["scores"].shape == (1, 64)
    dec, usage = predict_batch(m, b)
    assert len(dec[0]) == 2 and usage["output_tokens"] == 0
    assert abs(sum(dec[0][0]["probs"]) - 1.0) < 1e-5
    tg = [torch.tensor([0.7, 0.3]), torch.tensor([0.2, 0.8])]
    kinds = ["choice", "choice"]
    probs = [torch.tensor(dec[0][0]["probs"]), torch.tensor(dec[0][1]["probs"])]
    loss = rlcd_loss({"probs": probs}, tg, kinds)
    assert loss.isfinite() and brier(probs[0], tg[0]).isfinite()
    print("smoke OK", {k: round(v, 2) for k, v in
                        zip(["red", "blue"], dec[0][0]["probs"])}, usage)


def test_titan_converter():
    ex = [{"id": 1, "query": "q",
           "tools": json.dumps([{"name": "a", "description": "da"},
                                {"name": "b", "description": "db"}]),
           "answers": json.dumps([{"name": "b", "arguments": {}}])}]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(ex, f)
        p = f.name
    rows = titan_to_rows(Path(p))
    assert rows[0]["labels"]["tool"]["distribution"] == {"a": 0.0, "b": 1.0}
    print("titan converter OK")


def test_validation_catches_bad_data():
    # Probs don't sum to 1
    try:
        assert_probs_valid([0.5, 0.5, 0.5], "bad_probs")
        assert False, "should have raised"
    except ValidationError:
        pass

    # Missing fields
    try:
        assert_row_schema({"state": "x"}, "bad_row")
        assert False, "should have raised"
    except ValidationError:
        pass

    # Empty mixture
    try:
        assert_mixture_quality([], "empty")
        assert False, "should have raised"
    except ValidationError:
        pass

    # Dominant source
    try:
        rows = [{"state": "s", "questions": [{"key": "q", "type": "choice",
                "instructions": "test", "criteria": {"a": "a"}}],
                "targets": [[1.0]], "kinds": ["choice"], "provenance": "test-1"}]
        assert_mixture_quality(rows, "dominant")
        assert False, "should have raised"
    except ValidationError:
        pass

    # Valid mixture (2+ sources)
    rows = [{"state": "s", "questions": [{"key": "q", "type": "choice",
            "instructions": "test", "criteria": {"a": "a"}}],
            "targets": [[1.0]], "kinds": ["choice"], "provenance": "test-1"},
            {"state": {"query": "q2"}, "questions": [{"key": "q", "type": "choice",
            "instructions": "test", "criteria": {"a": "a"}}],
            "targets": [[1.0]], "kinds": ["choice"], "provenance": "other-2"}]
    stats = assert_mixture_quality(rows, "valid")
    assert stats["rows"] == 2

    # Batch keys validation
    try:
        assert_batch_keys({"input_ids": []}, "incomplete")
        assert False, "should have raised"
    except ValidationError:
        pass

    print("validation OK")


if __name__ == "__main__":
    test_parallel_forward()
    test_titan_converter()
    test_validation_catches_bad_data()
