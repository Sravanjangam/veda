# Applying the Research to VEDA v12

Where VEDA already stands, what the survey changes, and the concrete deltas.

## What v11 already has right
- ModernBERT-base 149M + decision head — the same encoder class as Laya (which wins its benchmark)
- Answer-code readout, zero output tokens
- Internal calibration ep1: 90.6% acc / Brier 0.087
- BFCL-selection k=5: 73.4%

## What the survey says to change (ranked by evidence)

### 1. Token budget is the highest-leverage knob (strong evidence)
The independent reproduction: CE-only at **1024/256** (0.789/0.0495) beat both CE-only at
512/192 (0.782/0.052) and the full Laya RLCD recipe at 512/192 (0.773/0.054). Change the
training and eval to the documented 1024-token context / 256-token option budget **before**
touching the loss. This is exactly the kind of free win VEDA needs.

### 2. Soft CE on teacher distributions beats the RL term (strong evidence)
RLCD's RL term is a noisy estimate of the CE gradient and never beat CE-only across 30 runs,
while making inference over-confident. **Use the teacher's gold distributions as soft targets
with plain soft-CE first.** Add the RL term only as a deliberate, measured over-confidence
budget (the `confident_miss`-style cost).

### 3. Use group-mean baseline, never group-std (theoretical + empirical)
Standard GRPO std-normalization provably induces overconfidence on stochastic outcomes
(Stanford). Laya already uses group-mean. If VEDA adds any policy-gradient term, use group
**mean**.

### 4. Soft targets need real disagreement (design requirement)
A calibrated decision model needs targets that capture true uncertainty: multi-annotator
data (financial_phrasebank tiered, hatexplain, ChaosNLI) or a Dirichlet consensus from
multiple raters. Hard one-hot labels cannot teach calibration. VEDA's position-bias finding
(55.3% gold-at-0) is a symptom of the same problem — targets carrying no distributional info.

### 5. Option shuffling + per-(type,count) temperature (confirmed fix)
- Shuffle option order every epoch, moving the answer to match (Laya `--shuffle-options`).
- Fit one temperature per (question type, option count) on a **held-out** slice. Never on
  training data. Remove any inherited `temperature_by_options` before writing a new fit.
  This alone moves ECE 0.466→0.081 on Laya's base checkpoint.

### 6. Discard hard-label reward terms (bug evidence)
open-spark-jev's ECE regression came from leaving a hard-label `correctness` term on next to
the Brier term. If the true posterior is not one-hot, correctness fights calibration.

## Data plan from the survey
Add these to the dense mixture (all fit the shared `state`/`question`/`kind`/`options`/`target` schema):
- `ZefanCai/Open-Jev-v1.1` train rows (147,139, choice/noul/score, provenance-tagged targets)
- `tasksource/tasksource-jev-typed-decisions` (default + vision later)
- `tasksource/tasksource-jev` preview (105K, grows to 575 tasks)
- `LocalLLaMA/typed-decisions` (1,200 train / 400 test) — the exact Laya benchmark; train on
  train, report on test for a head-to-head number vs Laya 0.766 and Jev 0.727
- `owl10/OpenJev-Decision-355K`, `Phanhai2804/decision-data-v1` (60,365)
- SelfJev `hardcases_r3` (38,628) and eval2 (frozen test)
- JevForge-Mind2Web (browser choice)
Filter by `metadata.target_basis` — exclude uniform/near-one-hot targets from the calibration
objective.

## Architecture deltas (unchanged from earlier plan, now reinforced)
- Marker budget 64 → 256/1024 to match the token-budget finding
- Hierarchical shortlist→decide head for Banking77-style high-cardinality choice
- Prefix-cache + chunked packing for 1000-parallel

## Concrete v12 acceptance gates
| Gate | Target | Reference |
|---|---|---|
| typed-decisions test acc | ≥ 0.766 | Laya fine-tuned beats Jev 0.727 |
| typed-decisions Brier | ≤ 0.066 | Laya card |
| internal cal Brier | ≤ 0.087 | v11 ep1 |
| token budget | 1024 ctx / 256 opt | the reproduction's winning config |
| ECE after temperature | ≤ 0.10 | Laya refit 0.081 |
| reversal stability | ≥ 80% | v11 at 55.2% |

## The single sentence
Train a ModernBERT-class encoder with **plain soft-CE on teacher distributions at 1024/256
tokens, shuffled options, and per-type temperatures** — and only then add a proper-scoring-rule
RL term, with a group-mean baseline, as a measured calibration budget. Laya reached 0.766 on
1,200 cases this way.
