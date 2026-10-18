# Training Recipes (Jev-class, extracted from shipped artifacts)

## Laya — the reference recipe (ModernBERT-large)

**Architecture** (421M total):
- Backbone: ModernBERT-large (395M, bidirectional, fully fine-tuned)
- Decision head trained from scratch: 2 transformer layers + **option-marker scorer** + act/escalate head
- Multilingual variant: mmBERT-base (22 layers, 256k vocab, 322M)
- **Every option scored at its own `[MASK]` token, softmaxed over that question's options**
- Answer space defined at request time → new schemas need no retraining
- Budget: 512 tokens/question, head_max_len 192 (English); 1024/256 (multilingual + typed-decisions)

**RLCD objective** (as described on the card):
- Policy reports a distribution; exploration adds **zero-mean Gaussian noise to the logits**
- Reward = strictly proper scoring rule: **log + spherical** (+ **ranked probability score** for ordinal `score`)
- Updates = **REINFORCE with group-mean baseline (GRPO-style)**
- Plus **soft cross-entropy** against the teacher distributions
- Multi-turn: **TD(λ=1.0)** over prefix slices

**Fine-tune hyperparameters** (`laya-train` defaults / Kaggle 2×T4 notebook):
| knob | value |
|---|---|
| epochs | 4 |
| effective batch | 64 seq (8 micro × 2 GPU × 4 accum) |
| lr | encoder 2.5e-5, head 1e-4 |
| optimizer | AdamW, cosine |
| memory | fp16 autocast, gradient checkpointing encoder+head, clip 1.0 |
| max_len / head_max_len | 1024 / 256 |
| max_tokens_per_batch | 4096 |
| calib slice | 400 items or 10%, whichever smaller |
| temps | one per question type, LBFGS on log-temp, clamp [0.1,10] |
| shuffle-options | off by default; `("choice",)` re-encodes each epoch |
| label-smoothing | 0.0 |
| time | 4–5 h on Kaggle free 2×T4 |

Trained on **only 1,200 cases / 6,000 decisions** → 0.766. Base zero-shot 0.362. The
capability in that benchmark comes almost entirely from fine-tuning.

## THE most important finding: the loss is not the lever, the token budget is

Independent reproduction (`zyvop.com`) took Laya's loop apart:
- RLCD's RL term is an evolution-strategies estimate of the gradient of a noise-smoothed
  proper scoring rule. As σ→0 it equals the cross-entropy gradient the CE term already gives.
- At real σ it makes inference **over-confident** (smoothed optimum matches target on
  average; inference reports the noise-free, sharper distribution). Fitted temperature rises
  1.14 → 2.42 as σ goes 0.25 → 4.
- Across 30 runs the RL term **never beat plain cross-entropy** on any accuracy or proper score.

| model | accuracy | Brier |
|---|---|---|
| CE-only (512/192) | 0.782 | 0.052 |
| RL+CE (Laya recipe) | 0.773 | 0.054 |
| **CE-only (1024/256)** | **0.789** | **0.0495** |
| Laya `typed-decisions` (reference) | 0.766 | 0.062 |

**Conclusion:** match the documented **1024-token context / 256-token option budget** and
plain soft-CE on the teacher distribution. Add RLCD's RL term only after that, and only for
a deliberate over-confidence budget (e.g. the `confident_miss` cost knob).

## Supporting theory (proper scoring rules for decisions)
- **RLCR** (arXiv:2507.16806): reward = correctness + Brier; any bounded proper scoring rule
  provably yields accurate + calibrated predictions. Log-likelihood is unbounded → can reward
  wrong answers. Code: rl-calibration.github.io
- **Rewarding Doubt** (ICLR 2026, arXiv:2503.02623): log scoring rule as RL reward; penalizes
  both over- and under-confidence; generalizes to unseen tasks. Code: pasta99/RewardingDoubt
- **GRPO induces overconfidence** (Stanford, Bereket & Leskovec): standard group **std**
  normalization causes overconfidence on stochastic outcomes; removing it fixes calibration.
  → RLCD implementations should use group **mean** baseline (as Laya does), not std-normalized GRPO.
- **openjev-rlcd** (arXiv:2609.38850): two stages — (1) calibrate the readout with a proper
  score on on-policy rationales (pathwise gradient only), (2) REINFORCE the rationales with
  the same proper score, score-function weight 0.3, leave-one-out baseline, KL anchor β=0.04.

## RLCD configuration knobs (SelfJev, Qwen3.5-4B, LoRA r64)
- reward weights: `log`, `brier`, `spherical` (all proper) + `accuracy` (not proper, keep a
  proper term beside it) + `confident_miss` cost (−1 per ≥0.9-confident wrong decision;
  `confident_miss=5` → best report drops from 0.95 to just under 0.9)
- `--samples 8` tries/question, Gaussian sd `--sigma 0.3`
- `--beta 0.05` KL to starting model (computed once before training)
- lr 5e-5 (fine-tune 2e-4); best checkpoint = lowest validation Brier
- fine-tune: LoRA r64 on attention + DeltaNet projections, lr 2e-4, 5% warmup + linear decay,
  batches of whole states packed to 16,384 tokens × 2 accum, per-layer activation checkpointing
- target = **0.5 × label + 0.5 × Jev probabilities** (on 69,528 questions; Jev ≥0.9 sure on 77%, hedges 15%, disagrees 8%)

## open-spark-jev "direct calibration" variant
- reward = Brier 1.0 only (`rm: 0.0`, `correctness: 0.0` explicitly off) + shaping:
  abstain 0.3, conservative 0.3, injection 0.5
- Documented bug: leaving `correctness` at effective 1.0 fought the Brier term whenever the
  true posterior wasn't one-hot and measurably worsened ECE. Disable hard-label terms.

## Common architecture across builders
1. **Answer-code / marker readout** — one token per option, score logits, softmax over that
   question's options only. Zero output tokens. Universally used.
2. **Shared-prefix batching** — state+question encoded once, K candidate rows share the prefix.
3. **Soft targets** — distributions, not hard labels.
4. **Two-part loss** — soft CE + proper scoring rule (or CE only, per the reproduction above).
5. **Post-hoc temperature** — fit per question type on a held-out slice, never on training data.
