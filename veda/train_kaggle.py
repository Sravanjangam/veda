"""VEDA Kaggle training: ModernBERT-base + parallel head, 2xT4.

Features:
- Flash Attention 2 (10-20% speedup)
- Gradient accumulation for effective larger batches
- LoRA for parameter-efficient fine-tuning
- Modern PyTorch APIs (no deprecations)
- Fully differentiable training loop (no grad breaks)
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

from veda.model import ParallelDecisionModel
from veda.pack import pack_row
from veda.train import soft_ce, brier, rps, assert_loss_valid
from veda.validate import assert_finite, assert_batch_keys


class MixDataset(Dataset):
    def __init__(self, path, tok, max_len=512):
        with open(path) as f:
            self.rows = [json.loads(l) for l in f if l.strip()]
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


def differentiable_probs(scores, temps, groups):
    """Compute probability distributions from raw scores (differentiable).

    Returns list of tensors, one per question group, with grad graph intact.
    """
    probs_list = []
    for g in sorted(set(groups.tolist())):
        idx = [i for i, gg in enumerate(groups.tolist()) if gg == g]
        z = scores[idx] / temps[idx].clamp(min=0.05)
        p = torch.softmax(z, dim=0)
        probs_list.append(p)
    return probs_list


def brier_eval(model, loader, device):
    """Mean Brier over loader (properly masked, not differentiable)."""
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for b, tgts, kinds in loader:
            b = {k: v.to(device) for k, v in b.items()}
            out = model(**{k: b[k] for k in
                            ("input_ids", "attention_mask", "marker_pos",
                             "marker_mask", "marker_group")})
            for s in range(out["scores"].shape[0]):
                mask = b["marker_mask"][s].bool()
                probs_list = differentiable_probs(
                    out["scores"][s][mask], out["temps"][s][mask], out["groups"][s][mask])
                for p, t in zip(probs_list, tgts[s]):
                    t_t = torch.tensor(t, device="cpu", dtype=torch.float32)
                    p_np = p.detach().cpu()
                    if p_np.shape[0] != t_t.shape[0]:
                        continue  # skip truncated rows
                    tot += ((p_np - t_t) ** 2).sum().item()
                    n += 1
    model.train()
    return tot / max(1, n)


def apply_lora(model, rank=8):
    """Apply LoRA to encoder for parameter-efficient fine-tuning."""
    try:
        from peft import LoraConfig, get_peft_model
        config = LoraConfig(
            r=rank, lora_alpha=rank * 2, target_modules=["q_proj", "k_proj", "v_proj"],
            lora_dropout=0.05, bias="none", task_type=None
        )
        model.encoder = get_peft_model(model.encoder, config)
        model.encoder.print_trainable_parameters()
        return model
    except ImportError:
        print("peft not available, training full model")
        return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="/kaggle/working/veda-out")
    ap.add_argument("--epochs", type=int, default=2,
                    help="v10 full-data: 2 epochs x 136K rows ~= 4h on 2xT4")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--resume", default=None, help="Resume from checkpoint path")
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--backbone", default="answerdotai/ModernBERT-base")
    args = ap.parse_args()

    # Auto-discover data path
    if args.data is None:
        import glob as _glob
        for c in ["/kaggle/input/veda-mixture", "/kaggle/input/sravan830-veda-mixture"]:
            if Path(c, "train.jsonl").exists():
                args.data = c
                break
        if args.data is None:
            found = _glob.glob("/kaggle/input/**/train.jsonl", recursive=True)
            if found:
                args.data = str(Path(found[0]).parent)
            else:
                raise FileNotFoundError("Cannot find train.jsonl")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"Memory: {props.total_memory / 1024**3:.1f}GB")

    tok = AutoTokenizer.from_pretrained(args.backbone)
    try:
        enc = AutoModel.from_pretrained(args.backbone,
                                         attn_implementation="flash_attention_2")
        print("Flash Attention 2 enabled")
    except Exception:
        enc = AutoModel.from_pretrained(args.backbone)
        print("Flash Attention not available, using default attention")

    model = ParallelDecisionModel(enc, enc.config.hidden_size).to(device)

    if args.lora_rank > 0:
        model = apply_lora(model, args.lora_rank)

    # Resume from checkpoint
    start_epoch, global_step = 0, 0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0)
        global_step = ckpt.get("global_step", 0)
        print(f"Resumed from {args.resume} at epoch {start_epoch}, step {global_step}")

    model.train()
    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {total_params:,} total, {train_params:,} trainable")

    train_ds = MixDataset(Path(args.data) / "train.jsonl", tok)
    cal_ds = MixDataset(Path(args.data) / "cal.jsonl", tok)
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, collate_fn=collate)
    cal_dl = DataLoader(cal_ds, batch_size=args.bs, collate_fn=collate)
    print(f"Data: {len(train_ds)} train, {len(cal_ds)} cal")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_dl) * args.epochs // args.grad_accum
    sched = get_linear_schedule_with_warmup(opt, total_steps // 10, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    prev_ece, rising, t0 = 1.0, 0, time.time()
    if start_epoch > 0:
        t0 -= start_epoch * len(train_dl) * 0.5  # rough estimate
    print(f"Training {args.epochs} epochs, ~{total_steps} steps, starting at epoch {start_epoch}")

    for ep in range(start_epoch, args.epochs):
        tot, steps = 0.0, 0
        opt.zero_grad()
        for bi, (b, tgts, kinds) in enumerate(train_dl):
            b = {k: v.to(device) for k, v in b.items()}

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out_ = model(**{k: b[k] for k in
                                 ("input_ids", "attention_mask", "marker_pos",
                                  "marker_mask", "marker_group")})

                # Build differentiable probability distributions
                all_probs = []
                all_targets = []
                all_kinds = []
                for s in range(out_["scores"].shape[0]):
                    mask = b["marker_mask"][s].bool()
                    probs_list = differentiable_probs(
                        out_["scores"][s][mask],
                        out_["temps"][s][mask],
                        out_["groups"][s][mask])
                    for p, t, k in zip(probs_list, tgts[s], kinds[s]):
                        all_probs.append(p)
                        all_targets.append(
                            torch.tensor(t, device=device, dtype=torch.float32))
                        all_kinds.append(k)

                # Compute loss directly from differentiable tensors
                loss = torch.tensor(0.0, device=device)
                n_valid = 0
                for p, t, k in zip(all_probs, all_targets, all_kinds):
                    if p.shape[0] != t.shape[0]:
                        continue  # skip size mismatch (truncated row)
                    loss = loss + soft_ce(p, t) + brier(p, t)
                    if k == "score":
                        loss = loss + rps(p, t)
                    n_valid += 1
                loss = loss / max(1, n_valid) / args.grad_accum

            if n_valid == 0:
                opt.zero_grad()
                continue  # skip batch with no valid groups

            scaler.scale(loss).backward()
            tot += loss.item() * args.grad_accum

            if (bi + 1) % args.grad_accum == 0:
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad()
                steps += 1

            if bi % 100 == 0:
                print(f"  ep{ep} batch{bi}: loss={loss.item():.4f}")

            # Rolling resume checkpoint: ONE file, overwritten (disk-safe).
            # Full per-batch checkpoints would fill Kaggle's ~20GB disk.
            if bi > 0 and bi % 500 == 0:
                torch.save({"model": model.state_dict(),
                            "opt": opt.state_dict(),
                            "epoch": ep, "global_step": global_step + steps},
                           out / "latest.pt")

        ece = brier_eval(model, cal_dl, device)
        dt = time.time() - t0
        print(f"epoch {ep}: loss={tot/max(1,len(train_dl)):.4f} "
              f"cal-brier={ece:.4f} time={dt/60:.1f}min", flush=True)
        torch.save(model.state_dict(), out / f"ep{ep}.pt")
        # Keep disk under Kaggle's limit: rolling window of 2 ep files + latest.pt
        stale = out / f"ep{ep-2}.pt"
        if stale.exists():
            stale.unlink()
        rising = rising + 1 if ece > prev_ece else 0
        prev_ece = ece
        if rising >= 2:
            print("ABORT: calibration rising 2 epochs.")
            break

    (out / "done.txt").write_text(f"done in {time.time()-t0:.0f}s\n")
    print(f"Training complete. Checkpoints: {out}")


if __name__ == "__main__":
    main()
