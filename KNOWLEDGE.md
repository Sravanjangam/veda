# VEDA Knowledge File v1 — codename map, strategies, data (2026-09-22)

Bookmark of everything researched before building.

## Codename legend

| Codename | Real thing | Role in VEDA |
|---|---|---|
| **LYNX** | Laya (ModernBERT-large) | Architecture to beat; RLCD training recipe source |
| **EAGLE** | Open-Jev (Zefan-Cai) | Control latents, fitted calibration, 79k CC0 dataset |
| **FALCON** | NanoJev (C-Tianyu) | Teacher distillation, 0.6B backbone reference |
| **TITAN** | xLAM-60k | Tool-calling supervision, 60k verified rows |
| **SHADOW** | Aguvis | Desktop grounding/action cohorts |
| **GEM** | Our 380-item internal seeds | Computer-use unique signal |
| **PRISM** | JevBench (231 public) | Measurement only — final eval |
| **TIGER** | TryCua/CUA | Computer-use runtime + 706K System 1 decision model |

## 1. Competitor map

| Codename | Arch | Size | Latency | Open? | Key idea |
|---|---|---|---|---|---|
| **LYNX** | ModernBERT-large + 2-layer head, [MASK] markers | 421M | 33ms T4 | Apache-2.0 | One pass over Q sequences, post-hoc temp buckets |
| **EAGLE** | Frozen Qwen + LoRA + scalar head | 2B/9B | 85–1016ms | Weights+data open | Per-candidate prompts, fitted temperature |
| **FALCON** | 0.6B backbone + RLCD pipeline | 0.6B | CPU-servable | MIT | Calibration-split methodology, lightweight teacher |
| **TITAN** | (tool schemas, no model) | — | — | CC-BY-4.0 | 60k verified tool-calling rows |
| **SHADOW** | (grounding data) | — | — | open | Desktop grounding/action pairs |

## 2. LYNX deep-dive + problems

Arch: bidirectional encoder fully fine-tuned + decision head (2 transformer
layers, option-marker scorer, act/escalate head). Each question = own sequence
(state repeated), batched in one forward pass. Option scores at [MASK] +
softmax. Temperature per (type, option-count) bucket fitted post-hoc.
Router = script (Unicode/lexicon) pre-forward dispatch.

Training: RLCD — report distribution, Gaussian logit noise, proper scoring
rules (log + spherical, RPS ordinal), REINFORCE + group-mean baseline
(GRPO-style), TD(1.0) multi-turn, + soft CE vs teacher. Kaggle 2×T4, 4–5h,
~30k questions → 0.766 typed-decisions.

Problems (P0 = must fix in VEDA):
- P0: state re-encoded Q times → O(Q·S) tokens.
- P0: fixed head budget → 77 options × ~3 tokens → Banking77 0.425.
- P0: calibration post-hoc (raw ECE 0.213); multilingual ships unfitted.
- P1: heuristic router, 7–10s cold loads; CPU fallback 10–15× slower.
- P1: pure classifier — no grounding pointer, no verification/execution.
- P1: base checkpoints near chance zero-shot (0.36); all capability from
  fine-tuning (i.e., the recipe matters more than the weights).

## 3. EAGLE deep-dive + problems

Arch: frozen decoder + LoRA(q/k/v/o) + scalar head init from Yes−No embedding
difference; last-token hidden per candidate prompt → scalar; softmax +
fitted temperature.

Training data (CC0!): 79.1k train + 4.67k calibration + val/test/ood with
control_latents (ambiguity/churn/frustration as first-class latents; targets
derived from latents — the honest-calibration engine).

Problems:
- P0: one forward pass PER CANDIDATE → 1015ms at 32 candidates; decoder tax
  for a classification job.
- P0: calibration is one fitted scalar, not trained.
- P1: hard tier wall — broad reasoning scales with size+data; small models
  need teachers, not just more rows.

## 4. What the others teach (steal these)

- Hierarchy groups+finals (EAGLE family) that works;
- Prefix-cache state once + one-token readouts (sglang variant);
- 400M encoder zero-shot on CPU is viable (jeff);
- Parallel micro-scorer decomposition as a PROTOTYPING pattern;
- Compatibility-check discipline + threshold guides.

## 5. Training data inventory (licensed, usable)

- **EAGLE** CC0: 79.1k train + 4.67k cal (control latents) — calibration core.
- **GEM**: 380 seed + 60 hardneg (computer-use/agentic unique).
- **TITAN** CC-BY-4.0: 60k verified tool schemas.
- **SHADOW**: desktop grounding/action cohorts.
- Rule: train on generated equivalents for benchmark tasks; evaluate on the
  real benchmarks; **PRISM** public 231 for final measurement only.

## 6. Strategy synthesis → VEDA-2 (frontier, fast, parallel, best)

Copy: RLCD proper-score training (LYNX) + control latents (EAGLE) +
hierarchy groups+finals + prefix-cache-once + honest audited evals + CPU story.
Reinvent: shared state encoding (O(S+slots), nobody does this) +
learned calibration heads (never uncalibrated-by-default) +
cascade-native serving (trained abstain threshold) + verification head
(execution-matched RLVR) + learned router (no heuristic dispatch).
Result targets: accuracy #1, ≤5ms single / ≤1.5ms amortized,
computer-use SOTA via grounding pointer + GEM data.
