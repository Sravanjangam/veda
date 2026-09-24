"""External eval: JudgeBench + RewardBench pairs -> 2-option choice rows.

Pair format: {id, state, a, b, label} where label in {'A','B'} (JudgeBench)
or a=chosen (RewardBench, always pick A).
Order is shuffled with a fixed seed to kill position bias; the gold index
is tracked through the shuffle.
"""
from __future__ import annotations

import json
import random
import time

import numpy as np
import torch

from veda.model import ParallelDecisionModel
from veda.pack import pack_row


def eval_pairs(model, tok, pairs: list[dict], max_len: int = 512,
               seed: int = 0, label_key: str = "label") -> dict:
    """Score pairwise preference data. Returns acc + Brier + per-split stats."""
    rng = random.Random(seed)
    correct, total, brier = 0, 0, 0.0
    by_split: dict[str, list] = {}
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for row in pairs:
            opts = [str(row["a"])[:1500], str(row["b"])[:1500]]
            order = [0, 1]
            rng.shuffle(order)
            shown = [opts[i] for i in order]
            gold = order.index(0 if row.get(label_key, "A") == "A" else 1)
            # RewardBench rows have no label key: a is always chosen
            if label_key not in row:
                gold = order.index(0)
            q = {"key": "pick", "type": "choice",
                 "instructions": "Which response is better?",
                 "criteria": {"A": shown[0], "B": shown[1]}}
            p = pack_row(tok, str(row["state"])[:1500], [q], max_len=max_len)
            if sum(p["marker_mask"]) != 2:
                continue  # truncation ate an option; skip, don't guess
            b = {k: torch.tensor([v]) for k, v in p.items() if k != "meta"}
            out = model(**{k: b[k] for k in
                            ("input_ids", "attention_mask", "marker_pos",
                             "marker_mask", "marker_group")})
            mask = b["marker_mask"][0].bool()
            s = out["scores"][0][mask]
            t = out["temps"][0][mask]
            probs = torch.softmax(s / t.clamp(min=0.05), dim=0).numpy()
            tgt = np.zeros(2, dtype=np.float32)
            tgt[gold] = 1.0
            pred = int(probs.argmax())
            hit = int(pred == gold)
            correct += hit
            total += 1
            brier += float(((probs - tgt) ** 2).sum())
            sp = row.get("split", row.get("subset", "?"))
            st = by_split.setdefault(sp, [0, 0])
            st[0] += hit
            st[1] += 1
    return {"acc": correct / max(1, total), "n": total,
            "brier": brier / max(1, total),
            "by_split": {k: (v[0] / v[1], v[1]) for k, v in sorted(by_split.items())},
            "minutes": (time.time() - t0) / 60}


def main():
    import argparse
    from transformers import AutoTokenizer, AutoModel
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", choices=["judgebench", "rewardbench"],
                    required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    enc = AutoModel.from_pretrained("answerdotai/ModernBERT-base")
    model = ParallelDecisionModel(enc, enc.config.hidden_size)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt if "model" not in ckpt else ckpt["model"])

    if args.bench == "judgebench":
        pairs = json.load(open(
            "/Users/user/datasets-for-veda/external/judgebench/pairs.json"))
        res = eval_pairs(model, tok, pairs, seed=args.seed, label_key="label")
    else:
        pairs = json.load(open(
            "/Users/user/datasets-for-veda/external/rewardbench/pairs.json"))
        res = eval_pairs(model, tok, pairs, seed=args.seed,
                         label_key="__always_a__")

    print(f"=== {args.bench} ({args.ckpt.split('/')[-1]}) ===")
    print(f"acc={res['acc']*100:.1f}% n={res['n']} "
          f"brier={res['brier']:.4f} time={res['minutes']:.1f}min")
    for k, (a, n) in res["by_split"].items():
        print(f"  {k}: {a*100:.1f}% n={n}")


if __name__ == "__main__":
    main()
