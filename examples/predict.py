"""Load a VEDA checkpoint on CPU and score two questions in a single pass."""
import argparse
import hashlib
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from veda.model import ParallelDecisionModel
from veda.pack import pack_row
from veda.serve import predict_batch

BASE = "answerdotai/ModernBERT-base"
REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
CHECKSUMS = Path(__file__).resolve().parents[1] / "release" / "SHA256SUMS"


def verify(path):
    expected = {line.split()[1]: line.split()[0] for line in CHECKSUMS.read_text().splitlines()}
    if path.name not in expected:
        raise ValueError("Use the original filename of a released checkpoint.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected[path.name]:
        raise ValueError(f"Checksum mismatch for {path.name}. Download the file again.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    verify(args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    config = AutoConfig.from_pretrained(BASE, revision=REVISION)
    model = ParallelDecisionModel(AutoModel.from_config(config), config.hidden_size)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.eval()

    state = "I was billed twice for my subscription. Please review the second charge."
    questions = [
        {"key": "queue", "type": "choice", "instructions": "Which team should review this?",
         "criteria": {"billing": "Payments or refunds", "support": "Technical support",
                      "account": "Sign-in or profile"}},
        {"key": "duplicate", "type": "noul",
         "instructions": "Does the customer report a duplicate charge?",
         "criteria": ["no", "yes"]},
    ]
    packed = pack_row(tokenizer, state, questions, max_len=512)
    labels = [list(q["criteria"]) for q in questions]
    if packed["meta"]["dropped"] or sum(packed["marker_mask"]) != sum(map(len, labels)):
        raise ValueError("Some options were truncated. Shorten the input.")
    batch = {k: torch.tensor([v]) for k, v in packed.items() if k != "meta"}
    decisions, _ = predict_batch(model, batch)
    print(state)
    for question, names, result in zip(questions, labels, decisions[0], strict=True):
        probs = {k: round(p, 4) for k, p in zip(names, result["probs"], strict=True)}
        print(question["key"], probs)


if __name__ == "__main__":
    main()
