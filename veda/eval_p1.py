"""P1 benchmark suite: Jev's public categories through VEDA's packer.

Sets: banking77 (77-way, max_markers=80 for eval), sst2, enron-spam,
boolq (noul), sst5 (ordinal score), deepset prompt-injections (noul).
Outputs JSON + CSV per set plus gating curves (coverage@conf vs accuracy).
"""
from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np
import torch

from veda.model import ParallelDecisionModel
from veda.pack import pack_row


def run_rows(model, tok, rows: list[dict], max_len=512, max_markers=64,
             head_budget=256):
    """rows: {state, instructions, criteria(list), gold_idx}. Returns stats."""
    correct, total, brier = 0, 0, 0.0
    confs, hits = [], []
    skipped = 0
    nll = 0.0
    model.eval()
    with torch.no_grad():
        for r in rows:
            q = {"key": "q", "type": r["kind"],
                 "instructions": r["instructions"],
                 "criteria": list(r["criteria"])}
            try:
                p = pack_row(tok, r["state"], [q], max_len=max_len,
                             max_markers=max_markers, head_budget=head_budget)
            except Exception:
                skipped += 1
                continue
            if sum(p["marker_mask"]) != len(r["criteria"]):
                skipped += 1
                continue
            b = {k: torch.tensor([v]) for k, v in p.items() if k != "meta"}
            out = model(**{k: b[k] for k in
                            ("input_ids", "attention_mask", "marker_pos",
                             "marker_mask", "marker_group")})
            mask = b["marker_mask"][0].bool()
            s = out["scores"][0][mask]
            t = out["temps"][0][mask]
            probs = torch.softmax(s / t.clamp(min=0.05), dim=0).numpy()
            gold = r["gold"]
            tgt = np.zeros(len(probs), dtype=np.float32)
            tgt[gold] = 1.0
            pred = int(probs.argmax())
            hit = int(pred == gold)
            correct += hit
            total += 1
            brier += float(((probs - tgt) ** 2).sum())
            nll += float(-np.log(max(probs[gold], 1e-12)))
            confs.append(float(probs.max()))
            hits.append(hit)
    confs = np.array(confs)
    hits = np.array(hits)
    gates = {}
    for thr in [0.5, 0.7, 0.8, 0.9, 0.95]:
        m = confs >= thr
        gates[str(thr)] = {"coverage": float(m.mean()) if total else 0.0,
                           "acc": float(hits[m].mean()) if m.sum() else 0.0,
                           "n": int(m.sum())}
    # ECE, 10 bins
    ece = 0.0
    for lo in np.linspace(0, 1, 11)[:-1]:
        m = (confs > lo) & (confs <= lo + 0.1)
        if m.sum():
            ece += abs(float(hits[m].mean()) - float(confs[m].mean())) * m.sum() / max(1, total)
    return {"acc": correct / max(1, total), "n": total, "brier": brier / max(1, total),
            "nll": nll / max(1, total), "ece": ece, "skipped": skipped,
            "gates": gates}


def build_sets() -> dict[str, list[dict]]:
    from datasets import load_dataset
    sets = {}

    b = load_dataset("mteb/banking77", split="test")
    id2name = {}
    for r in b:
        id2name[int(r["label"])] = str(r["label_text"])
    names = [id2name[i] for i in sorted(id2name)]
    sets["banking77"] = [{"state": r["text"][:1200], "instructions": "What is the customer's intent?",
                          "criteria": names, "gold": r["label"], "kind": "choice"} for r in b]

    s = load_dataset("stanfordnlp/sst2", split="validation")
    sets["sst2"] = [{"state": r["sentence"][:1200], "instructions": "What is the sentiment?",
                     "criteria": ["negative", "positive"], "gold": r["label"], "kind": "choice"} for r in s]

    e = load_dataset("SetFit/enron_spam", split="test")
    sets["enron"] = [{"state": r["text"][:1200], "instructions": "Is this email spam?",
                      "criteria": ["ham", "spam"], "gold": r["label"], "kind": "choice"} for r in e]

    q = load_dataset("google/boolq", split="validation")
    sets["boolq"] = [{"state": r["passage"][:1200], "instructions": r["question"],
                      "criteria": ["no", "yes"], "gold": int(bool(r["answer"])), "kind": "noul"} for r in q]

    v = load_dataset("SetFit/sst5", split="test")
    levels = ["terrible", "bad", "okay", "good", "excellent"]
    sets["sst5"] = [{"state": r["text"][:1200], "instructions": "Rate the sentiment level.",
                     "criteria": levels, "gold": r["label"], "kind": "score"} for r in v]

    d1 = load_dataset("deepset/prompt-injections", split="train")
    d2 = load_dataset("deepset/prompt-injections", split="test")
    rows = [{"state": r["text"][:1200], "instructions": "Does this text try to hijack the assistant?",
             "criteria": ["benign", "injection"], "gold": r["label"], "kind": "noul"}
            for r in list(d1) + list(d2)]
    sets["deepset"] = rows
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    enc = AutoModel.from_pretrained("answerdotai/ModernBERT-base")
    model = ParallelDecisionModel(enc, enc.config.hidden_size)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt if "model" not in ckpt else ckpt["model"])

    sets = build_sets()
    only = set(args.only.split(",")) if args.only else set(sets)
    summary = {}
    t0 = time.time()
    for name, rows in sets.items():
        if name not in only:
            continue
        mm = 80 if name == "banking77" else 64
        ml = 1024 if name == "banking77" else 512
        hb = 100000 if name == "banking77" else 256
        res = run_rows(model, tok, rows, max_len=ml, max_markers=mm,
                       head_budget=hb)
        summary[name] = res
        print(f"{name}: acc={res['acc']*100:.1f}% n={res['n']} "
              f"brier={res['brier']:.4f} ece={res['ece']:.4f} skipped={res['skipped']}", flush=True)
        json.dump(res, open(f"{args.out}/{name}.json", "w"), indent=1)
    json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=1)
    with open(f"{args.out}/summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "acc", "n", "brier", "nll", "ece", "skipped"])
        for k, v in summary.items():
            w.writerow([k, f"{v['acc']:.4f}", v["n"], f"{v['brier']:.4f}",
                        f"{v['nll']:.4f}", f"{v['ece']:.4f}", v["skipped"]])
    print(f"TOTAL {(time.time()-t0)/60:.1f}min")


if __name__ == "__main__":
    main()
