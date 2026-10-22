"""Training pipeline components: config, param groups, schedule, calibration.

The recipe this module implements is documented in `research/training-recipes.md`:
encoder and head train at different rates, the schedule is cosine with warmup,
gradients are clipped, the best checkpoint is chosen on held-out Brier, and
temperature is fitted after training on a calibration slice rather than learned
from the training objective.

Every function here is CPU-only and free of Hugging Face downloads so the
pipeline can be tested without a GPU or network.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

SCHEDULES = ("cosine", "linear")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for one training run.

    Args:
        backbone: Hugging Face encoder id the decision head sits on.
        epochs: Number of passes over the mixture.
        lr_encoder: Learning rate for encoder parameters.
        lr_head: Learning rate for the decision, temperature, and abstain heads.
        weight_decay: AdamW decay applied to matrices, never to biases or norms.
        batch_size: Rows per forward pass.
        grad_accum: Micro-batches accumulated per optimizer step.
        max_len: Packed sequence length in tokens.
        head_budget: Tokens reserved per question for option markers.
        warmup_ratio: Fraction of total steps spent warming up.
        schedule: `cosine` or `linear` decay after warmup.
        clip: Max gradient norm; 0 disables clipping.
        seed: Seed shared by data order and option shuffling.
        lora_rank: LoRA rank for the encoder; 0 trains the encoder fully.
        grad_checkpoint: Enable encoder gradient checkpointing to save memory.
        out: Directory receiving checkpoints, metrics, and temperatures.
    """

    backbone: str = "answerdotai/ModernBERT-base"
    epochs: int = 4
    lr_encoder: float = 2.5e-5
    lr_head: float = 1e-4
    weight_decay: float = 0.01
    batch_size: int = 16
    grad_accum: int = 2
    max_len: int = 1024
    head_budget: int = 256
    warmup_ratio: float = 0.05
    schedule: str = "cosine"
    clip: float = 1.0
    seed: int = 0
    lora_rank: int = 0
    grad_checkpoint: bool = False
    out: str = "checkpoints/veda-out"

    def to_dict(self) -> dict:
        """Return the config as a JSON-serializable dict."""
        return asdict(self)


def validate_config(cfg: TrainingConfig) -> None:
    """Raise `ValueError` for values the training loop cannot honour."""
    if cfg.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {cfg.epochs}")
    if cfg.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {cfg.batch_size}")
    if cfg.grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {cfg.grad_accum}")
    if cfg.max_len < 64:
        raise ValueError(f"max_len must be >= 64, got {cfg.max_len}")
    if cfg.head_budget < 8:
        raise ValueError(f"head_budget must be >= 8, got {cfg.head_budget}")
    if cfg.lr_encoder <= 0 or cfg.lr_head <= 0:
        raise ValueError(
            f"learning rates must be positive, got encoder={cfg.lr_encoder} "
            f"head={cfg.lr_head}")
    if cfg.weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {cfg.weight_decay}")
    if not 0.0 <= cfg.warmup_ratio < 1.0:
        raise ValueError(f"warmup_ratio must be in [0, 1), got {cfg.warmup_ratio}")
    if cfg.schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {SCHEDULES}, got {cfg.schedule!r}")
    if cfg.clip < 0:
        raise ValueError(f"clip must be >= 0, got {cfg.clip}")
    if cfg.lora_rank < 0:
        raise ValueError(f"lora_rank must be >= 0, got {cfg.lora_rank}")


def _is_no_decay(name: str, param: torch.Tensor) -> bool:
    """Biases and parameters up to one dimension are norms, not matrices."""
    return param.ndim <= 1 or name.endswith(".bias")


def build_param_groups(model: nn.Module, cfg: TrainingConfig) -> list[dict]:
    """Split trainable parameters into encoder/head x decay/no-decay groups.

    Args:
        model: Model exposing an `encoder` attribute plus head parameters.
        cfg: Source of learning rates and weight decay.

    Returns:
        Optimizer param groups in the order encoder-decay, encoder-no-decay,
        head-decay, head-no-decay; empty groups are omitted.
    """
    enc_decay, enc_no_decay = [], []
    head_decay, head_no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        in_encoder = name == "encoder" or name.startswith("encoder.")
        if _is_no_decay(name, param):
            (enc_no_decay if in_encoder else head_no_decay).append(param)
        else:
            (enc_decay if in_encoder else head_decay).append(param)

    groups = [
        {"params": enc_decay, "lr": cfg.lr_encoder, "weight_decay": cfg.weight_decay},
        {"params": enc_no_decay, "lr": cfg.lr_encoder, "weight_decay": 0.0},
        {"params": head_decay, "lr": cfg.lr_head, "weight_decay": cfg.weight_decay},
        {"params": head_no_decay, "lr": cfg.lr_head, "weight_decay": 0.0},
    ]
    return [g for g in groups if g["params"]]


def build_scheduler(optimizer: Optimizer, total_steps: int,
                    warmup_ratio: float, kind: str = "cosine") -> LambdaLR:
    """Warm up linearly, then decay cosine or linearly to zero.

    Args:
        optimizer: Optimizer whose param groups provide `initial_lr`.
        total_steps: Optimizer steps the schedule spans; at least 1.
        warmup_ratio: Fraction of `total_steps` spent warming up.
        kind: `cosine` or `linear`.

    Returns:
        A `LambdaLR` that scales every group's initial learning rate.
    """
    if kind not in SCHEDULES:
        raise ValueError(f"kind must be one of {SCHEDULES}, got {kind!r}")
    total = max(1, int(total_steps))
    warmup = max(0, min(total, int(total * warmup_ratio)))

    def factor(step: int) -> float:
        if warmup > 0 and step < warmup:
            return step / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        if kind == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0 - progress

    return LambdaLR(optimizer, factor)


def clip_gradients(model: nn.Module, max_norm: float) -> float:
    """Clip gradients in place and return the pre-clip total norm."""
    if max_norm <= 0:
        return 0.0
    return float(nn.utils.clip_grad_norm_(model.parameters(), max_norm))


def _soft_ce_over_groups(logits: torch.Tensor, groups: torch.Tensor,
                         targets: list[torch.Tensor]) -> torch.Tensor:
    """Pooled soft cross-entropy over every question group, batched by group id."""
    total = torch.zeros((), dtype=logits.dtype)
    used = 0
    for g in sorted(set(groups.tolist())):
        idx = [i for i, gg in enumerate(groups.tolist()) if gg == g]
        if used >= len(targets):
            break
        probs = torch.softmax(logits[idx], dim=0).clamp_min(1e-12)
        target = targets[used].to(probs.device, probs.dtype)
        if target.shape[0] != probs.shape[0]:
            continue
        total = total - (target * probs.log()).sum()
        used += 1
    return total / max(1, used)


def fit_temperature(groups: list[torch.Tensor], targets: list[torch.Tensor],
                    lo: float = 0.1, hi: float = 10.0, iters: int = 50) -> float:
    """Fit one post-hoc temperature on held-out logits by minimizing soft CE.

    Args:
        groups: Raw option scores per question group, one 1-D tensor each.
        targets: Teacher distributions aligned with `groups`.
        lo: Lower clamp on the returned temperature.
        hi: Upper clamp on the returned temperature.
        iters: LBFGS iterations.

    Returns:
        A positive scalar temperature clamped to `[lo, hi]`. Returns 1.0 when
        there is nothing to fit, which leaves the model unchanged.

    Raises:
        ValueError: If `groups` and `targets` differ in length or `lo >= hi`.
    """
    if len(groups) != len(targets):
        raise ValueError(
            f"groups({len(groups)}) != targets({len(targets)})")
    if lo >= hi:
        raise ValueError(f"lo({lo}) must be < hi({hi})")
    usable = [(z, y) for z, y in zip(groups, targets) if z.shape == y.shape]
    if not usable:
        return 1.0

    zs = [z.detach().float() for z, _ in usable]
    ys = [y.detach().float() for _, y in usable]

    def nll(log_temp: torch.Tensor) -> torch.Tensor:
        temp = log_temp.exp()
        total = torch.zeros(())
        for z, y in zip(zs, ys):
            probs = torch.softmax(z / temp, dim=-1).clamp_min(1e-12)
            total = total - (y * probs.log()).sum()
        return total / len(zs)

    log_temp = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=iters,
                            line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = nll(log_temp)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_temp.detach().exp().clamp(lo, hi))


def fit_temperatures_by_kind(kinds: Iterable[str], groups: list[torch.Tensor],
                             targets: list[torch.Tensor], min_rows: int = 32,
                             lo: float = 0.1, hi: float = 10.0) -> dict[str, float]:
    """Fit one temperature per question kind, falling back to global pooling.

    Per-kind temperatures are only meaningful with enough calibration rows, so a
    kind with fewer than `min_rows` groups uses the pooled fit instead.

    Args:
        kinds: Question kind for each group, parallel to `groups`.
        groups: Raw option scores per question group.
        targets: Teacher distributions aligned with `groups`.
        min_rows: Minimum groups a kind needs before it gets its own temperature.
        lo: Lower clamp on every returned temperature.
        hi: Upper clamp on every returned temperature.

    Returns:
        `{"default": <pooled>, "<kind>": <temperature>, ...}`.
    """
    kind_list = list(kinds)
    if len(kind_list) != len(groups):
        raise ValueError(
            f"kinds({len(kind_list)}) != groups({len(groups)})")
    out = {"default": fit_temperature(groups, targets, lo=lo, hi=hi)}
    by_kind: dict[str, list[int]] = {}
    for i, kind in enumerate(kind_list):
        by_kind.setdefault(str(kind), []).append(i)
    for kind, idx in by_kind.items():
        if len(idx) < min_rows:
            continue
        out[kind] = fit_temperature(
            [groups[i] for i in idx], [targets[i] for i in idx], lo=lo, hi=hi)
    return out


class MetricLogger:
    """Append-only JSONL metrics log with an in-memory copy.

    Args:
        path: Destination file; parent directories are created.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict] = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.records.append(json.loads(line))

    def log(self, record: dict) -> None:
        """Append one record and flush it to disk immediately."""
        self.records.append(dict(record))
        with open(self.path, "a") as fh:
            fh.write(json.dumps(record) + "\n")

    def summary(self) -> dict:
        """Return the last record per epoch plus the best-Brier epoch."""
        by_epoch: dict[int, dict] = {}
        for rec in self.records:
            if "epoch" in rec:
                by_epoch[int(rec["epoch"])] = rec
        best = min(by_epoch.values(), key=lambda r: r.get("brier", math.inf),
                   default=None)
        return {"epochs": len(by_epoch), "best": best,
                "last": self.records[-1] if self.records else None}


class BestTracker:
    """Keep the lowest metric seen and the epoch that produced it.

    Args:
        lower_is_better: Set `False` to track a maximum such as accuracy.
    """

    def __init__(self, lower_is_better: bool = True) -> None:
        self.lower_is_better = lower_is_better
        self.best: float = math.inf if lower_is_better else -math.inf
        self.best_epoch: int | None = None

    def update(self, value: float, epoch: int) -> bool:
        """Record `value`; return `True` when it replaces the previous best."""
        better = value < self.best if self.lower_is_better else value > self.best
        if not better:
            return False
        self.best, self.best_epoch = value, epoch
        return True


def save_checkpoint(path: str | Path, payload: dict) -> None:
    """Write a checkpoint atomically so a killed run cannot leave a torn file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    """Load a checkpoint written by `save_checkpoint`.

    Raises:
        FileNotFoundError: If `path` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint at {path}")
    return torch.load(path, map_location=map_location, weights_only=True)
