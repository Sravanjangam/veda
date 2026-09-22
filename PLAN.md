# VEDA — Parallel System-One Decision Models

Target: parallel decision maker (all questions/actions/tools in one forward
pass), minimal ms per decision, #1 accuracy on every published number,
20× efficiency vs Laya/Jev.

## 20× target (measurable)

- Accuracy: outright #1 — typed-decisions 0.80+, Banking77 0.88+,
  AG News 0.96+, DAIR 0.62+, soft-acc 0.62+, raw ECE <0.12.
- Efficiency: single-query ≤5ms on T4, amortized ≤1.5ms at batch
  (20×+ cheaper per 1k decisions), self-hosted $0.

## Architecture (not a Laya copy)

1. Shared state encoding — encode once, questions attend via marker
   cross-attention. O(S + slots), not O(slots × S).
2. In-graph hierarchy — coarse shortlist → fine decide, trained end-to-end
   (Banking77 weapon).
3. Learned calibration — per-question temperature + abstain/escalate heads,
   proper-score RLCD from step zero (log + spherical + RPS).
4. Cascade-native serving — small specialist answers, confidence gates
   escalation (trained threshold, not bolted on).
5. Verification head — expected post-action state for computer-use RLVR.
6. Control-latent training — ambiguity latents make honesty reward-optimal.
7. Backbone: ModernBERT-base (149M). Cascade fast tier: ~40M class.

## Data (in this repo)

- `shards/` — 380 seed items, 16 categories (see README-seed.md + MANIFEST).
- `external/xlam_function_calling_60k.json` — 60k execution-verified tool
  rows (CC-BY-4.0).
- OpenJev 79.1k train + calibration (CC0): pulled at train time, not vendored.

## Phases

- P0 data assembly → P1 recipe port + CPU smoke → P2 Kaggle 2×T4 train +
  temp fit → P3 same-harness eval → P4 hierarchy + distill → P5 serve +
  publish. ~12h to first measured model; week 2 to #1 claim.
- Rules: below-parity at epoch 2 → pivot backbone; numbers reported raw
  first, fitted second.
