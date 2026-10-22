"""VEDA Kaggle training: ModernBERT + parallel head on 2xT4.

Follows `research/training-recipes.md`:
- separate encoder and head learning rates
- cosine schedule with linear warmup
- gradient accumulation and clipping
- best checkpoint chosen on held-out Brier
- post-hoc temperature fitted on the calibration slice after training

Loss stays soft-CE + Brier + RPS as designed; gradient break points are avoided
by building the probability tensors differentiably from raw scores.
"""
import argparse
import glob as _glob
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from veda.model import ParallelDecisionModel
from veda.pack import pack_row
from veda.train import soft_ce, brier, rps
from veda.trainer import (SCHEDULES, BestTracker, MetricLogger, TrainingConfig,
                          build_param_groups, build_scheduler, clip_gradients,
                          fit_temperatures_by_kind, load_checkpoint,
                          save_checkpoint, validate_config)

MODEL_KEYS = ("input_ids", "attention_mask", "marker_pos",
              "marker_mask", "marker_group")


class MixDataset(Dataset):
    def __init__(self, path, tok, max_len=1024, head_budget=256):
        with open(path) as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        self.tok, self.max_len = tok, max_len
        self.head_budget = head_budget

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        state = r["state"] if isinstance(r["state"], str) else json.dumps(r["state"])
        packed = pack_row(self.tok, state, r["questions"], max_len=self.max_len,
                          head_budget=self.head_budget)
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


def evaluate(model, loader, device, collect=False):
    """Held-out Brier, accuracy, and optional raw logits for calibration."""
    model.eval()
    tot, groups, correct = 0.0, 0, 0
    collected = {"groups": [], "targets": [], "kinds": []}
    with torch.no_grad():
        for b, tgts, kinds in loader:
            b = {k: v.to(device) for k, v in b.items()}
            out = model(**{k: b[k] for k in MODEL_KEYS})
            for s in range(out["scores"].shape[0]):
                mask = b["marker_mask"][s].bool()
                slots = out["groups"][s][mask]
                group_ids = sorted(set(slots.tolist()))
                probs_list = differentiable_probs(
                    out["scores"][s][mask], out["temps"][s][mask], slots)
                for gi, (p, t, k) in enumerate(zip(probs_list, tgts[s], kinds[s])):
                    t_t = torch.tensor(t, dtype=torch.float32)
                    p_cpu = p.detach().cpu()
                    if p_cpu.shape[0] != t_t.shape[0]:
                        continue  # truncated row: its targets no longer align
                    tot += ((p_cpu - t_t) ** 2).sum().item()
                    correct += int(int(p_cpu.argmax()) == int(t_t.argmax()))
                    groups += 1
                    if collect:
                        idx = [i for i, gg in enumerate(slots.tolist())
                               if gg == group_ids[gi]]
                        collected["groups"].append(
                            out["scores"][s][mask][idx].detach().cpu())
                        collected["targets"].append(t_t)
                        collected["kinds"].append(k)
    model.train()
    metrics = {"brier": tot / max(1, groups),
               "accuracy": correct / max(1, groups), "groups": groups}
    return (metrics, collected) if collect else metrics


def apply_lora(model, rank=8, alpha=16):
    """Apply LoRA to the encoder for parameter-efficient fine-tuning."""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        print("peft not available, training full model")
        return model
    config = LoraConfig(
        r=rank, lora_alpha=alpha, target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type=None,
    )
    model.encoder = get_peft_model(model.encoder, config)
    model.encoder.print_trainable_parameters()
    return model


def build_config(args) -> TrainingConfig:
    """Resolve CLI flags over `TrainingConfig` defaults.

    `--lr` is a shorthand that sets both encoder and head rates; the split flags
    win when supplied.
    """
    defaults = TrainingConfig()
    lr = args.lr if args.lr is not None else None
    cfg = TrainingConfig(
        backbone=args.backbone or defaults.backbone,
        epochs=args.epochs,
        lr_encoder=(args.lr_encoder if args.lr_encoder is not None
                    else (lr if lr is not None else defaults.lr_encoder)),
        lr_head=(args.lr_head if args.lr_head is not None
                 else (lr if lr is not None else defaults.lr_head)),
        weight_decay=(defaults.weight_decay if args.weight_decay is None
                      else args.weight_decay),
        batch_size=args.bs,
        grad_accum=args.grad_accum,
        max_len=args.max_len,
        head_budget=args.head_budget,
        warmup_ratio=(defaults.warmup_ratio if args.warmup_ratio is None
                      else args.warmup_ratio),
        schedule=args.schedule or defaults.schedule,
        clip=defaults.clip if args.clip is None else args.clip,
        seed=args.seed,
        lora_rank=args.lora_rank,
        grad_checkpoint=args.grad_checkpoint,
        out=args.out,
    )
    validate_config(cfg)
    return cfg


def discover_data(explicit: str | None) -> Path:
    """Resolve the mixture directory, checking the usual Kaggle mounts."""
    if explicit is not None:
        return Path(explicit)
    for candidate in ["/kaggle/input/veda-mixture", "/kaggle/input/sravan830-veda-mixture"]:
        if Path(candidate, "train.jsonl").exists():
            return Path(candidate)
    found = _glob.glob("/kaggle/input/**/train.jsonl", recursive=True)
    if not found:
        raise FileNotFoundError("Cannot find train.jsonl; pass --data")
    return Path(found[0]).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="checkpoints/veda-out")
    ap.add_argument("--epochs", type=int, default=4,
                    help="recipe default: 4 epochs, ~4-5h on 2xT4")
    ap.add_argument("--lr", type=float, default=None,
                    help="shorthand: sets both encoder and head LR")
    ap.add_argument("--lr-encoder", type=float, default=None)
    ap.add_argument("--lr-head", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--head-budget", type=int, default=256)
    ap.add_argument("--warmup-ratio", type=float, default=None)
    ap.add_argument("--schedule", default=None, choices=list(SCHEDULES))
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="Resume from checkpoint path")
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--min-cal-rows", type=int, default=32,
                    help="calibration groups a kind needs for its own temperature")
    args = ap.parse_args()

    cfg = build_config(args)
    data_dir = discover_data(args.data)

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"Memory: {props.total_memory / 1024**3:.1f}GB")

    tok = AutoTokenizer.from_pretrained(cfg.backbone)
    try:
        enc = AutoModel.from_pretrained(cfg.backbone,
                                        attn_implementation="flash_attention_2")
        print("Flash Attention 2 enabled")
    except Exception:
        enc = AutoModel.from_pretrained(cfg.backbone)
        print("Flash Attention not available, using default attention")
    if cfg.grad_checkpoint and hasattr(enc, "gradient_checkpointing_enable"):
        enc.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")

    model = ParallelDecisionModel(enc, enc.config.hidden_size).to(device)

    if cfg.lora_rank > 0:
        model = apply_lora(model, cfg.lora_rank)

    opt = torch.optim.AdamW(build_param_groups(model, cfg))

    start_epoch, global_step, ckpt = 0, 0, {}
    if args.resume and Path(args.resume).exists():
        ckpt = load_checkpoint(args.resume, map_location=device)
        model.load_state_dict(ckpt.get("model", ckpt))
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        print(f"Resumed from {args.resume} at epoch {start_epoch}, step {global_step}")

    model.train()
    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {total_params:,} total, {train_params:,} trainable")
    print(f"Config: {json.dumps(cfg.to_dict())}")

    train_ds = MixDataset(data_dir / "train.jsonl", tok, cfg.max_len, cfg.head_budget)
    cal_ds = MixDataset(data_dir / "cal.jsonl", tok, cfg.max_len, cfg.head_budget)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          collate_fn=collate)
    cal_dl = DataLoader(cal_ds, batch_size=cfg.batch_size, collate_fn=collate)
    print(f"Data: {len(train_ds)} train, {len(cal_ds)} cal")

    steps_per_epoch = max(1, len(train_dl) // cfg.grad_accum)
    total_steps = steps_per_epoch * max(1, cfg.epochs - start_epoch)
    sched = build_scheduler(opt, total_steps, cfg.warmup_ratio, cfg.schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    metrics = MetricLogger(out / "metrics.jsonl")
    best = BestTracker(lower_is_better=True)
    for rec in metrics.records:
        if "epoch" in rec and "brier" in rec:
            best.update(float(rec["brier"]), int(rec["epoch"]))

    prev_ece, rising, t0 = 1.0, 0, time.time()
    print(f"Training {cfg.epochs} epochs, ~{total_steps} steps, "
          f"starting at epoch {start_epoch}")

    for ep in range(start_epoch, cfg.epochs):
        ep_t0 = time.time()
        tot, steps = 0.0, 0
        opt.zero_grad()
        for bi, (b, tgts, kinds) in enumerate(train_dl):
            b = {k: v.to(device) for k, v in b.items()}
            n_valid = 0

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out_ = model(**{k: b[k] for k in MODEL_KEYS})

                all_probs, all_targets, all_kinds = [], [], []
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

                loss = torch.tensor(0.0, device=device)
                for p, t, k in zip(all_probs, all_targets, all_kinds):
                    if p.shape[0] != t.shape[0]:
                        continue  # truncated row: targets no longer align
                    loss = loss + soft_ce(p, t) + brier(p, t)
                    if k == "score":
                        loss = loss + rps(p, t)
                    n_valid += 1
                loss = loss / max(1, n_valid) / cfg.grad_accum

            if n_valid == 0:
                opt.zero_grad()
                continue  # nothing valid in this batch

            scaler.scale(loss).backward()
            tot += loss.item() * cfg.grad_accum

            if (bi + 1) % cfg.grad_accum == 0:
                scaler.unscale_(opt)
                clip_gradients(model, cfg.clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad()
                steps += 1

            if bi % 100 == 0:
                print(f"  ep{ep} batch{bi}: loss={loss.item():.4f}")

            # Rolling resume checkpoint: ONE file, overwritten (disk-safe).
            # Per-batch checkpoints would fill Kaggle's ~20GB disk.
            if bi > 0 and bi % 500 == 0:
                save_checkpoint(out / "latest.pt", {
                    "model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": ep, "global_step": global_step + steps,
                    "config": cfg.to_dict(),
                })

        val = evaluate(model, cal_dl, device)
        lrs = [g["lr"] for g in opt.param_groups]
        record = {"epoch": ep, "loss": tot / max(1, len(train_dl)),
                  "brier": val["brier"], "accuracy": val["accuracy"],
                  "cal_groups": val["groups"],
                  "lr_encoder": lrs[0] if lrs else 0.0,
                  "lr_head": lrs[-1] if lrs else 0.0,
                  "steps": steps, "seconds": time.time() - ep_t0,
                  "train_rows": len(train_ds)}
        metrics.log(record)
        print(f"epoch {ep}: loss={record['loss']:.4f} "
              f"cal-brier={val['brier']:.4f} acc={val['accuracy']:.3f} "
              f"time={(time.time() - ep_t0) / 60:.1f}min", flush=True)

        payload = {"model": model.state_dict(), "opt": opt.state_dict(),
                   "epoch": ep, "global_step": global_step + steps,
                   "metrics": record, "config": cfg.to_dict()}
        save_checkpoint(out / f"ep{ep}.pt", payload)
        if best.update(val["brier"], ep):
            save_checkpoint(out / "best.pt", payload)
            print(f"  new best checkpoint: brier={val['brier']:.4f} (epoch {ep})")

        # Keep disk under Kaggle's limit: rolling window of 2 ep files + latest.pt
        stale = out / f"ep{ep - 2}.pt"
        if stale.exists():
            stale.unlink()

        rising = rising + 1 if val["brier"] > prev_ece else 0
        prev_ece = val["brier"]
        if rising >= 2:
            print("ABORT: calibration rising 2 epochs.")
            break

    print("Fitting post-hoc temperatures on the calibration slice...")
    _, collected = evaluate(model, cal_dl, device, collect=True)
    temps = fit_temperatures_by_kind(collected["kinds"], collected["groups"],
                                     collected["targets"],
                                     min_rows=args.min_cal_rows)
    (out / "temperatures.json").write_text(json.dumps(temps, indent=2) + "\n")
    print(f"  temperatures: {json.dumps(temps)}")

    (out / "done.txt").write_text(f"done in {time.time() - t0:.0f}s\n")
    print(f"Training complete. Best brier={best.best:.4f} at epoch {best.best_epoch}."
          f" Checkpoints: {out}")


if __name__ == "__main__":
    main()
