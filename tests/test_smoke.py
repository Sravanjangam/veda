"""CPU smoke: random tiny encoder, no downloads. Verifies shapes, one-pass
parallel decisions, loss math, and xLAM converter."""
import torch
from transformers import BertConfig, BertModel

from veda.data import ours_to_targets, xlam_to_rows
from veda.model import ParallelDecisionModel
from veda.pack import pack_row
from veda.serve import predict_batch
from veda.train import brier, rlcd_loss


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
          {"key": "ok", "type": "noul", "instructions": "is ok?"}]
    # noul needs 2 markers: emulate via criteria pair
    qs[1] = {"key": "ok", "type": "choice", "instructions": "is ok?",
             "criteria": {"no": "no", "yes": "yes"}}
    row = pack_row(t, "state opt", qs, max_len=64)
    b = {k: torch.tensor([v]) if not isinstance(v, dict) else v for k, v in row.items()
         if k != "meta"}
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


def test_xlam_converter():
    import json, tempfile, os
    ex = [{"id": 1, "query": "q",
           "tools": json.dumps([{"name": "a", "description": "da"},
                                {"name": "b", "description": "db"}]),
           "answers": json.dumps([{"name": "b", "arguments": {}}])}]
    p = os.path.join(tempfile.mkdtemp(), "x.json")
    json.dump(ex, open(p, "w"))
    rows = xlam_to_rows(__import__("pathlib").Path(p))
    assert rows[0]["labels"]["tool"]["distribution"] == {"a": 0.0, "b": 1.0}
    print("converter OK")


if __name__ == "__main__":
    test_parallel_forward()
    test_xlam_converter()
