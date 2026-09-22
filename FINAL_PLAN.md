# VEDA Final Plan (confirmed baseline, 2026-09-22)

Goal: parallel System-One decision maker — every question/action/tool in one
forward pass; #1 accuracy on every published number; 20× efficiency; best
open computer-use model. Full background: KNOWLEDGE.md. Targets: PLAN.md.

## Locked decisions

- Backbone: ModernBERT-base (149M). Cascade fast tier later (~40M class).
  Multilingual: stage 2 (e5-small class), English first.
- Data: OpenJev CC0 79.1k + ours 380 + xLAM-60k (in repo) + teacher-ensemble
  relabel for soft accuracy. JevBench-public 231 = measurement only.
- Method: RLCD (proper scores, GRPO baseline) + control latents + hierarchy
  + learned calibration + cascade + verification head.
- Rules: epoch-2 parity gate (else pivot backbone); numbers raw first,
  fitted second; no benchmark-train contamination.

## 12-hour sprint (to first measured model)

| H | Work | Exit gate |
|---|---|---|
| 0–2 | OpenJev pull + converter + frozen mixture + manifests | mixture parses, eval hashes locked |
| 2–4 | Recipe port (ModernBERT-base + parallel head), Kaggle env ready | CPU overfit test: loss falls |
| 4–9 | Kaggle 2×T4 train (4 epochs) + temperature fit | checkpoint + ECE curves |
| 9–12 | Same-harness eval (typed-decisions, AG News, DAIR, Banking77, SST-5, ScreenSpot-0shot, T4 p50) | numbers table vs Laya/Jev |

Expected sprint outcome: parity-grade accuracy, ~10–15ms latency, computer-use
capability live. (Full expectation table: chat 2026-09-22.)

## Week 2 (to #1 claim)

Hierarchy in-graph (Banking77 ≥0.85), ensemble teachers (soft-acc ≥0.58),
40M distill + cascade + cache + INT8 (≤1.5ms amortized), multilingual stage,
OSWorld/WebArena + JevBench-public final measurement, publish.

## Budget

Teacher API $200–500 (only money Kaggle can't replace). ~100–200 paid
GPU-hours for final sweeps. xLAM terms: accepted (file in repo).
