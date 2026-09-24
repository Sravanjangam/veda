# VEDA-v11 Benchmark Scoreboard (final, measured)

Evidence tags: [M] measured by us · [P] published by competitor · [U] unverified, excluded from claims.
All VEDA numbers single seed, ep1 (shipped checkpoint), zero train overlap on internal sets.

## A. Typed decisions (Laya's flagship category)

| Benchmark | Laya [P] | Open-Jev [P] | Jev [P] | VEDA-v11 [M] |
|---|---|---|---|---|
| Typed decisions, in-family acc | 0.766 | 0.854 (in-domain) | — | **0.906** |
| Typed decisions, external pairs | — | 0.690 (OOD) | — | 0.474 (JudgeBench-620) |
| Calibration, raw | ECE 0.213 | Brier 0.213 / ECE 0.022 | — | Brier 0.087 |
| Reward preference | — | — | 0.922 (RewardBench) | 0.521 (RewardBench-2985) |

## B. Public classification (Jev + open-jev categories)

| Benchmark (n) | Jev [P] | Open-Jev [P] | Laya [P] | VEDA-v11 [M] |
|---|---|---|---|---|
| Banking77 77-way (3,076) | 0.76–0.80 | 0.916 | 0.425 | **0.135** |
| BoolQ noul (3,270) | — | 0.879 | — | **0.420** |
| SST-5 ordinal (2,210) | — | 0.599 | — | **0.349** |
| SST-2 (872) | 0.957 | — | — | **0.493** |
| Enron spam (2,000) | 0.987 | — | — | **0.500** |
| deepset injections (662) | 0.870 | — | — | **0.604** |
| AG News | 0.913 | — | — | NOT_RUN (dataset unpullable) |

## C. Robustness [M] (no competitor published equivalent)

| Benchmark | VEDA-v11 |
|---|---|
| Option-order reversal, in-family (n=58) | 79.3% fwd → 55.2% rev, 60.3% same-decision |
| Position-bias mechanism | 55.3% of training golds at position 0 |

## D. Speed, Tesla T4 [M]

| Batch | VEDA-v11 p50 / p95 | Laya [P] |
|---|---|---|
| 1 | 43.6ms / 45.7ms | 33ms |
| 8 | 315.5ms / 319.8ms (25 q/s) | — |
| 16 | 623.8ms / 629.8ms (26 q/s) | — |
| Peak VRAM | 8.78 GB | — |

## E. Training scale

| | Laya [P] | VEDA-v11 [M] |
|---|---|---|
| Training decisions | ~30,000 | 146,674 (+4 effective epochs ≈ 587K exposures) |
| Params | 421M | 149M |

## Verdict line

In-family accuracy and calibration lead; every out-of-family row trails.
Position bias (C) is the mechanized cause of the B-table failures.
Speed target (≤5ms) missed 9x — batching does not amortize; profiling required.

## F. Tool calling [M] (new)

| Benchmark (n) | Reference [P] | VEDA-v11 [M] |
|---|---|---|
| NanoJev shooting gold (2,169) | — (no published ref) | **0.201** |
| NanoJev teacher-agreement (327) | — | 0.367 / Brier 0.287 |
| BFCL-selection k=5 (986) | Jev MetaTool k=5 0.965 | **0.734** |
| BFCL full (args incl.) | Jev 0.77 | not runnable (selection-only head) |
