# datasets-for-veda — Final Decision Datasets (seed-v1)

System-One / Jev / Laya-style decision data for RLCD training. Built
2026-09-21 by parallel builder agents from openjev + Laya knowledge
(non-autoregressive choice/score/noul with soft calibrated labels).

## Contents

- `shards/` — 19 JSONL files, 380 items total:
  - 16 base shards × 20 (invoice, security, support, observability, banking,
    news, emotion, nli, sentiment, guardrails, desktop_gui, browser_dom,
    terminal_ops, tool_routing, workflow_dag, harness_memory)
  - 3 hard-negative variant files × 20 (desktop_gui, browser_dom,
    terminal_ops), linked via `hard_negative_of` + `flip`
- `README-seed.md` — original build notes, schema, benchmark map, beat-Jev plan
- `MANIFEST.txt` — per-file counts + validation stamp

## Schema (per line)

`id, category, benchmark_map, state{}, questions[], labels{}, provenance`
(+ `hard_negative_of`, `flip` on variants).
Types: `choice` (distribution over criteria), `score` (distribution +
expected index), `noul` (p_true). All distributions sum to 1.0 (validated).

## Provenance

Labels are single-teacher seed estimates (`seed-v1`), not calibrated
frontier-ensemble distributions. Before RLCD: relabel audit slice with a
teacher ensemble, fit per-(type, option-count) temperatures, scale up waves.
