"""CPU tests for the training pipeline: config, param groups, schedule,
post-hoc temperature, metrics, and atomic checkpoints."""
import json

import pytest
import torch
from torch import nn

from veda.trainer import (BestTracker, MetricLogger, TrainingConfig,
                          build_param_groups, build_scheduler, clip_gradients,
                          fit_temperature, fit_temperatures_by_kind,
                          load_checkpoint, save_checkpoint, validate_config)


class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
        self.head = nn.Linear(8, 1)
        self.temp_head = nn.Linear(8, 1)


def test_config_defaults_validate():
    cfg = TrainingConfig()
    validate_config(cfg)
    assert cfg.schedule == "cosine"
    assert cfg.lr_encoder < cfg.lr_head


@pytest.mark.parametrize("field,value", [
    ("epochs", 0),
    ("batch_size", 0),
    ("grad_accum", 0),
    ("max_len", 32),
    ("head_budget", 4),
    ("lr_encoder", 0.0),
    ("weight_decay", -1.0),
    ("warmup_ratio", 1.0),
    ("schedule", "step"),
    ("clip", -1.0),
    ("lora_rank", -1),
])
def test_config_rejects_invalid(field, value):
    cfg = TrainingConfig(**{field: value})
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_param_groups_split_encoder_head_and_decay():
    groups = build_param_groups(Dummy(), TrainingConfig())
    assert len(groups) == 4
    enc_decay, enc_no_decay, head_decay, head_no_decay = groups
    assert [p.shape for p in enc_decay["params"]] == [torch.Size([8, 8])]
    assert len(enc_no_decay["params"]) == 3  # linear bias, layernorm weight+bias
    assert [p.shape for p in head_decay["params"]] == [torch.Size([1, 8]),
                                                       torch.Size([1, 8])]
    assert len(head_no_decay["params"]) == 2
    assert enc_decay["lr"] == TrainingConfig().lr_encoder
    assert head_decay["lr"] == TrainingConfig().lr_head
    assert enc_no_decay["weight_decay"] == 0.0
    assert head_no_decay["weight_decay"] == 0.0


def test_param_groups_skip_frozen():
    model = Dummy()
    for p in model.encoder.parameters():
        p.requires_grad = False
    groups = build_param_groups(model, TrainingConfig())
    assert all(g["lr"] == TrainingConfig().lr_head for g in groups)


def test_scheduler_warmup_then_cosine():
    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = build_scheduler(opt, total_steps=100, warmup_ratio=0.1, kind="cosine")
    assert param_lr(opt) == 0.0
    for _ in range(10):
        opt.step()
        sched.step()
    assert param_lr(opt) == pytest.approx(1.0, abs=1e-6)
    for _ in range(40):
        sched.step()
    assert 0.2 < param_lr(opt) < 0.8
    for _ in range(50):
        sched.step()
    assert param_lr(opt) < 0.02


def test_scheduler_linear_decays_monotonically():
    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = build_scheduler(opt, total_steps=20, warmup_ratio=0.0, kind="linear")
    seen = []
    for _ in range(20):
        opt.step()
        sched.step()
        seen.append(param_lr(opt))
    assert seen[0] > seen[-1]
    assert all(a >= b for a, b in zip(seen, seen[1:]))


def param_lr(opt):
    return opt.param_groups[0]["lr"]


def test_scheduler_rejects_unknown_kind():
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    with pytest.raises(ValueError):
        build_scheduler(opt, 10, 0.1, "step")


def test_clip_gradients_returns_norm_and_clips():
    model = nn.Linear(4, 1)
    model(torch.ones(2, 4)).sum().backward()
    norm = clip_gradients(model, 0.01)
    assert norm > 0.01
    total = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters()))
    assert total.item() == pytest.approx(0.01, abs=1e-5)
    assert clip_gradients(model, 0.0) == 0.0


def test_fit_temperature_recovers_known_scale():
    torch.manual_seed(0)
    groups, targets = [], []
    for _ in range(400):
        z = torch.randn(4)
        groups.append(z)
        targets.append(torch.softmax(z / 2.0, dim=-1))
    fitted = fit_temperature(groups, targets)
    assert fitted == pytest.approx(2.0, abs=0.15)


def test_fit_temperature_clamps_and_handles_empty():
    assert fit_temperature([], []) == 1.0
    z = torch.tensor([100.0, -100.0])
    y = torch.tensor([0.5, 0.5])
    assert 0.1 <= fit_temperature([z], [y], lo=0.1, hi=10.0) <= 10.0


def test_fit_temperature_rejects_mismatch():
    with pytest.raises(ValueError):
        fit_temperature([torch.zeros(2)], [])
    with pytest.raises(ValueError):
        fit_temperature([torch.zeros(2)], [torch.zeros(2)], lo=1.0, hi=1.0)


def test_temperatures_by_kind_falls_back_when_sparse():
    torch.manual_seed(0)
    groups, targets, kinds = [], [], []
    for i in range(200):
        z = torch.randn(3)
        groups.append(z)
        targets.append(torch.softmax(z / 1.5, dim=-1))
        kinds.append("choice")
    for i in range(5):
        z = torch.randn(3)
        groups.append(z)
        targets.append(torch.softmax(z / 3.0, dim=-1))
        kinds.append("score")
    temps = fit_temperatures_by_kind(kinds, groups, targets, min_rows=32)
    assert set(temps) == {"default", "choice"}
    assert temps["choice"] == pytest.approx(1.5, abs=0.2)


def test_metric_logger_roundtrip(tmp_path):
    path = tmp_path / "metrics.jsonl"
    logger = MetricLogger(path)
    logger.log({"epoch": 0, "brier": 0.2, "accuracy": 0.5})
    logger.log({"epoch": 1, "brier": 0.1, "accuracy": 0.7})
    assert len(path.read_text().splitlines()) == 2

    reloaded = MetricLogger(path)
    assert len(reloaded.records) == 2
    summary = reloaded.summary()
    assert summary["epochs"] == 2
    assert summary["best"]["epoch"] == 1
    assert summary["last"]["accuracy"] == 0.7
    assert json.loads(path.read_text().splitlines()[0])["brier"] == 0.2


def test_best_tracker_both_directions():
    low = BestTracker(lower_is_better=True)
    assert low.update(0.5, 0) is True
    assert low.update(0.6, 1) is False
    assert low.update(0.4, 2) is True
    assert (low.best, low.best_epoch) == (0.4, 2)

    high = BestTracker(lower_is_better=False)
    assert high.update(0.5, 0) is True
    assert high.update(0.4, 1) is False
    assert high.update(0.9, 2) is True
    assert high.best == 0.9


def test_checkpoint_roundtrip_is_atomic(tmp_path):
    path = tmp_path / "nested" / "ckpt.pt"
    payload = {"model": {"w": torch.ones(2)}, "epoch": 3,
               "config": {"epochs": 4}}
    save_checkpoint(path, payload)
    loaded = load_checkpoint(path)
    assert loaded["epoch"] == 3
    assert torch.equal(loaded["model"]["w"], torch.ones(2))
    assert not (tmp_path / "nested" / "ckpt.pt.tmp").exists()


def test_load_checkpoint_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "absent.pt")
