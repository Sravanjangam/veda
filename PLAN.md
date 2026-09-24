# VEDA — Parallel System-One Decision Models

Target: parallel decision maker (all questions/actions/tools in one forward
pass), minimal ms per decision, #1 accuracy on every published number,
20× efficiency vs LYNX/EAGLE.

## 20× target (measurable)
yes
- Accuracy: outright #1 — typed-decisions 0.80+, Banking77 0.88+,
  AG News 0.96+, DAIR 0.62+, soft-acc 0.62+, raw ECE <0.12.
- Efficiency: single-query ≤5ms on T4, amortized ≤1.5ms at batch
  (20×+ cheaper per 1k decisions), self-hosted $0.

## Architecture (not a LYNX copy)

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

## Data (on disk, codenames)

- `shards/` — **GEM**: 380 seed items, 16 categories (see README-seed.md + MANIFEST).
- `external/titan.json` — **TITAN**: 60k verified tool-calling rows (CC-BY-4.0).
- `external/eagle/` — **EAGLE**: 79.1k train + 4.67k cal (CC0, control latents).
- `external/falcon-weights/` — **FALCON**: teacher distillation weights (MIT).
- `external/aguvis-sample.jsonl` — **SHADOW**: desktop grounding samples.

## Phases

- P0 data assembly → P1 recipe port + CPU smoke → P2 Kaggle 2×T4 train +
  temp fit → P3 same-harness eval → P4 hierarchy + distill → P5 serve +
  publish. ~12h to first measured model; week 2 to #1 claim.
- Rules: below-parity at epoch 2 → pivot backbone; numbers reported raw
  first, fitted second.
