# Datasets for Jev-Class Decision Models

Schema shared by almost all of them: `state` (text/JSON), `question`/`questions`,
`kind` ∈ {choice, noul, score}, `options`, `target` (distribution or [p_true]),
plus `metadata` (provenance, target_basis). Options order is significant.

## Typed-decision training sets

| Dataset | Size | Notes |
|---|---|---|
| **LocalLLaMA/typed-decisions** | 1,200 train / 400 test × 5 Q = 6,000 / 2,000 decisions | The reference benchmark; 4 workflows (agent-trace observability, customer service, invoice processing, security incidents); teacher gold distributions |
| **j3st3r666/s1-laya-typed-decisions** | same, SystemOne format (`state`/`questions`/`gold`) | Direct mirror with labels |
| **ZefanCai/Open-Jev-v1.1** | 326,619 records (147,139 train) | `community-hard-mix-v2-final`; redistributable projection; `record_json` decodes original; targets may be synthetic-rule / stochastic / human / uniform-optimal |
| **tasksource/tasksource-jev-typed-decisions** | configs: default / full / filtered-full / vision | Hundreds of curated Tasksource tasks; classification, MC, ordered ratings, probabilities, visual reasoning |
| **tasksource/tasksource-jev** | 105,000 preview (575-task build running) | Runtime-defined decisions; criteria = source label names; deterministic (no shuffle) |
| **owl10/OpenJev-Decision-355K** | 355K | Includes SQuAD2 answer_support, numeric_unit_boundary, etc. |
| **Phanhai2804/decision-data-v1** | 60,365 | 3 stages; minimal positive/negative pairs; shuffled seed 20261014; banking-intent + contract-clause |
| **SelfJev data** | 93,237 questions / 12 datasets | `all.jsonl.gz`; hardcases r3 38,628; eval2 1,991 (frozen test); target 0.5×label + 0.5×Jev |
| **JevForge-Mind2Web** | website-disjoint | Browser choice decisions from Mind2Web annotations, with label distributions for missing fields |
| **NanoJev-Data** | unified-games-v1 | Maze/Snake/Basic/Predict-Position; hard + soft arms, 10.9K each |
| **JevForge/jev-playground-rlcd-v0** | 4,500 + 500 | RLCD playground |

## Classic datasets, recast as decisions (soft targets)
- Multi-annotator permit real uncertainty: `takala/financial_phrasebank` (tiered agreement),
  `hatexplain`, ChaosNLI (used by openjev-rlcd)
- Binary/NLI: BoolQ, SuperGLUE/COPA, MNLI, SST-2, SST-5, Enron intent, Banking77
- Judge/eval: JudgeBench, RewardBench, JudgeLM-100K, Prometheus Feedback
- Computer-use: WebLINX, Mind2Web, BFCL (simple/multiple/irrelevance/live_*)

## Target-quality rule (from Open-Jev card)
Targets are distributions over options, **not automatically empirical uncertainty**. Read
`metadata.target_basis`: exact synthetic rules | known stochastic construction | human
annotations | uniform sets of optimal actions. Supervision/provenance fields are NOT model
input — model input is only `state`, `question`, `kind`, `options`.

## Provenance / licensing to watch
- Open-Jev v1.1 omits 2,053 Wikispeedia records (unverified redistribution license)
- tasksource-jev is an **independent transformation**, not official TypeSafe/OpenJev
- j3st3r666 mirror: "licenza originale non specificata — uso interno/training"
- SelfJev: LLM labels are NOT ground truth; training labels come from authored targets
  checked by a blind judge; Jev answers never decide a training label
