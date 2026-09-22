# System-One Decision Dataset — seed-v1 (SAVED)

380 items: 16 base shards × 20 + 60 hard-negative variants (desktop_gui,
browser_dom, terminal_ops). Built 2026-09-21 by parallel builder agents.
Format: JSONL shards in `shards/` (`*.hardneg.jsonl` = adversarial variants).
All items machine-validated: parses as JSON, distributions sum to 1.0, score
lengths match criteria, expected = weighted index, label keys match question
keys, ids unique, variants linked via `hard_negative_of` + `flip`.

## Schema (per line)

- `id`, `category`, `benchmark_map`, `state` (object), `questions[]`, `labels{}`, `provenance`
- Question types: `choice` (criteria dict, distribution over options),
  `score` (criteria list, distribution + expected index), `noul` (p_true)
- Labels are single-teacher estimates (`provenance: seed-v1`), NOT calibrated
  frontier-ensemble distributions. Refine with teacher ensembles before RLCD.

## Benchmark map

| Shard | Items | Maps to |
|---|---|---|
| invoice_processing | 20 | typed-decisions/invoice |
| security_incidents | 20 | typed-decisions/security |
| customer_service | 20 | typed-decisions/support |
| agent_observability | 20 | typed-decisions/trace |
| banking_intent | 20 | Banking77 (high-cardinality choice) |
| news_topics | 20 | AG News |
| emotion | 20 | DAIR Emotion |
| nli | 20 | XNLI |
| sentiment_ordinal | 20 | SST-5 (ordinal score density) |
| guardrails | 20 | moderation / jailbreak |
| desktop_gui | 20 | OSWorld (a11y-tree actions) |
| browser_dom | 20 | WebArena (DOM actions + traps) |
| terminal_ops | 20 | SWE-adjacent (safe commands, destructive traps at ~0) |
| tool_routing | 20 | Berkeley Function-Calling |
| workflow_dag | 20 | typed-decisions/workflows (branch decisions) |
| harness_memory | 20 | router (memory + small/frontier routing) |

## Beating Jev: where the headroom is (from Laya's published gaps)

1. High-cardinality choice (Jev 0.870 vs Laya 0.425 on Banking77) —
   `banking_intent` stresses 10-20 options; next: hierarchical shortlist data.
2. Soft distribution matching (0.580 vs 0.471) — every label here is a full
   distribution; next: distill from frontier-teacher ensembles, not one model.
3. Ordinal scores (SST-5 weakest) — `sentiment_ordinal` gives dense 5-level
   distributions across the spectrum.
4. Calibration — fit per-(type, option-count) temperatures on held-out splits
   before trusting probabilities (Laya: ECE 0.466 → 0.081 this way).

## Scale-up

Same builder prompts, more waves per category (target: 1k+ items each), then:
dedup by state hash, teacher-ensemble relabel of a 10% audit slice, temperature
splits, Kaggle 2xT4 RLCD fine-tune on ModernBERT-large + decision head.
