#!/usr/bin/env python
"""VEDA Kaggle training: ModernBERT-base + parallel head, 2xT4, ~4-5h.

Run on Kaggle with GPU enabled:
1. Upload this script as a Kaggle kernel
2. Add dataset: sravan830/veda-mixture
3. Enable GPU (2xT4)
4. Run

Output: model checkpoints in /kaggle/working/veda-out/
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

# Add veda to path
sys.path.insert(0, "/kaggle/input/veda-mixture")
sys.path.insert(0, str(Path(__file__).parent.parent))

from veda.model import ParallelDecisionModel
from veda.pack import pack_row
from veda.train import rlcd_loss
from veda.validate import assert_loss_valid, assert_finite


class MixDataset(Dataset):
    def __init__(self, path: Path, tok, max_len: int = 512):
        self.rows = [json.loads(l) for l in open(path) if l.strip()]
        self.tok, self.max_len = tok, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        state = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"])
        packed = pack_row(self.tok, state, r["questions"], max_len=self.max_len)
        return packed, r["targets"], r["kinds"]


def collate(batch):
    packs, tgts, kinds = zip(*batch)
    out = {}
    for k in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "marker_group"):
        out[k] = torch.tensor([p[k] for p in packs])
    return out, tgts, kinds


def brier_eval(model, loader, device) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for b, tgts, kinds in loader:
            b = {k: v.to(device) for k, v in b.items()}
            out = model(**{k: b[k] for k in
                            ("input_ids", "attention_mask", "marker_pos",
                             "marker_mask", "marker_group")})
            assert_finite(out["scores"], "eval scores")
            for s in range(out["scores"].shape[0]):
                dec = model.decide(out["scores"][s], out["temps"][s], out["groups"][s])
                for d, t in zip(dec, tgts[s]):
                    t = torch.tensor(t, device="cpu", dtype=torch.float32)
                    p = torch.tensor(d["probs"])
                    tot += ((p - t) ** 2).sum().item()
                    n += 1
    model.train()
    return tot / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/kaggle/input/veda-mixture")
    ap.add_argument("--out", default="/kaggle/working/veda-out")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--backbone", default="answerdotai/ModernBERT-base")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f}GB")

    tok = AutoTokenizer.from_pretrained(args.backbone)
    enc = AutoModel.from_pretrained(args.backbone)
    model = ParallelDecisionModel(enc, enc.config.hidden_size).to(device)
    model.train()
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    train_ds = MixDataset(Path(args.data) / "train.jsonl", tok)
    cal_ds = MixDataset(Path(args.data) / "cal.jsonl", tok)
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate)
    cal_dl = DataLoader(cal_ds, batch_size=args.bs, collate_fn=collate)
    print(f"Train: {len(train_ds)} rows, Cal: {len(cal_ds)} rows")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = get_linear_schedule_with_warmup(
        opt, len(train_dl) // 10, len(train_dl) * args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    prev_ece, rising = 1.0, 0
    t0 = time.time()
    for ep in range(args.epochs):
        tot = 0.0
        for bi, (b, tgts, kinds) in enumerate(train_dl):
            b = {k: v.to(device) for k, v in b.items()}
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                out_ = model(**{k: b[k] for k in
                                 ("input_ids", "attention_mask", "marker_pos",
                                  "marker_mask", "marker_group")})
                probs, tt = [], []
                for s in range(out_["scores"].shape[0]):
                    dec = model.decide(out_["scores"][s], out_["temps"][s],
                                       out_["groups"][s])
                    for d, t in zip(dec, tgts[s]):
                        probs.append(torch.tensor(
                            d["probs"], device=device, dtype=torch.float32))
                        tt.append(torch.tensor(
                            t, device=device, dtype=torch.float32))
                loss = rlcd_loss({"probs": probs}, tt,
                                 [k for ks in kinds for k in ks])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            if bi % 100 == 0:
                print(f"  ep {ep} batch {bi}: loss {loss.item():.4f}")
        ece = brier_eval(model, cal_dl, device)
        dt = time.time() - t0
        print(f"epoch {ep}: loss {tot / max(1, len(train_dl)):.4f} "
              f"cal-brier {ece:.4f} time {dt/60:.1f}min", flush=True)
        torch.save(model.state_dict(), out / f"ep{ep}.pt")
        rising = rising + 1 if ece > prev_ece else 0
        prev_ece = ece
        if rising >= 2:
            print("ABORT: raw calibration rising 2 epochs (see FINAL_PLAN).")
            break
    (out / "done.txt").write_text(f"train complete, {time.time()-t0:.0f}s\n")
    print(f"Training complete. Checkpoints at {out}")


if __name__ == "__main__":
    main()
