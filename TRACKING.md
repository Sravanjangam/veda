# VEDA Tracking — Complete Audit Trail

## Codename legend

| Codename | What | License |
|---|---|---|
| **LYNX** | Architecture to beat (ModernBERT-large, 421M) | Apache-2.0 |
| **EAGLE** | Teacher data + calibration (79k CC0) | CC0 |
| **FALCON** | Teacher distillation (0.6B, MIT) | MIT |
| **TITAN** | Tool-calling data (60k, CC-BY-4.0) | CC-BY-4.0 |
| **SHADOW** | Desktop grounding data | open |
| **GEM** | Our 380 internal seeds | own |
| **PRISM** | Final eval benchmark | — |
| **TIGER** | Computer-use runtime + 706K System 1 model (MIT) | MIT |

## What we built (step by step)

### Step 0: Research & Planning
- **Researched 30+ competitors** (LYNX, EAGLE, FALCON, TITAN, SHADOW, jeff, openjev-sglang, etc.)
- **Found Toloka** (platform.toloka.ai) for post-training LoRA distillation
- **Found TIGER** (trycua/cua, 26k stars) for computer-use integration
- **Locked architecture**: Shared-encoder parallel decision, ModernBERT-base (149M)
- **Locked training**: RLCD (proper scores) + control latents + learned calibration

### Step 1: Data Collection
- **EAGLE**: 79,116 train + 4,672 calibration rows (CC0)
- **TITAN**: 60,000 tool-calling rows (CC-BY-4.0)
- **GEM**: 380 seed items, 16 categories (own data)
- **FALCON**: Teacher weights downloading (MIT)
- **TIGER**: CUA-S1 weights 706K params (MIT)
- All on disk at `datasets-for-veda/external/`

### Step 2: Mixture Assembly
- Built `train.jsonl` (28,320 rows) + `cal.jsonl` (4,672 rows)
- Sources: EAGLE 20k (70.6%) + TITAN 8k (28.2%) + GEM 320 (1.1%)
- **Validated**: no duplicates, no source >90%, schema compliance
- Uploaded to Kaggle: `sravan830/veda-mixture`

### Step 3: Core Code (6 modules)
| Module | Lines | What it does |
|---|---|---|
| `model.py` | 82 | ParallelDecisionModel: shared encoder + marker pooling + calibration heads |
| `pack.py` | 66 | Single-sequence packing: state + questions + [MASK] markers |
| `data.py` | 80 | EAGLE/TITAN/GEM converters to unified schema |
| `train.py` | 55 | RLCD loss: soft-CE + Brier + RPS + KL trust region |
| `serve.py` | 37 | Batched parallel inference with timing |
| `validate.py` | 118 | Validation gates for every module |

### Step 4: Training Script
- `train_kaggle.py` with:
  - Flash Attention 2 (10-20% speedup)
  - LoRA (parameter-efficient fine-tuning)
  - Gradient accumulation (effective larger batches)
  - Modern PyTorch APIs (no deprecation warnings)
  - Properly masked evaluation (fixed critical bug)

### Step 5: Bug Fixes (Critical)
| Bug | Impact | Fix |
|---|---|---|
| `brier_eval` unmasked positions | Early-stopping signal wrong | Added mask before decide() |
| `clamp(min=0)` silent corruption | Wrong model representations | Raise ValueError |
| `total_mem` attribute | AttributeError on modern PyTorch | Changed to total_memory |
| Duplicate calibration IDs | Duplicate detection broken | Added unique index |
| 12 resource leaks | Memory issues | Wrapped in `with` blocks |

### Step 6: Validation Gates
Every function now validates before returning:
- Schema compliance (required fields, types)
- Numeric validity (finite, in-range)
- Distribution properties (sum to 1, non-negative)
- Shape consistency (tensor dimensions match)
- Mixture quality (no duplicates, balanced sources)

## Architecture improvements applied

| Improvement | Source | Impact |
|---|---|---|
| Flash Attention 2 | ModernBERT | 10-20% faster |
| LoRA adapters | PEFT | Parameter-efficient fine-tuning |
| Gradient accumulation | Training best practice | Effective larger batch |
| Padding-free training | ModernBERT | Eliminates wasted compute |
| Learned calibration | VEDA design | Never uncalibrated-by-default |
| Shared state encoding | VEDA design | O(S+slots) vs O(Q×S) |

## Kaggle status

| Item | Status | URL |
|---|---|---|
| Dataset | LIVE | https://www.kaggle.com/datasets/sravan830/veda-mixture |
| Training script | In dataset | `train_notebook.py` |
| GitHub repo | Pushed | https://github.com/Sravanjangam/veda |

## How to start training

Go to https://www.kaggle.com/datasets/sravan830/veda-mixture:
1. Click **"New Notebook"**
2. Set **GPU → T4 x2**
3. Copy-paste `train_notebook.py` into a cell
4. Run — ~4-5 hours to first checkpoint

## Next steps (after training)
1. Download checkpoints from Kaggle
2. Run PRISM eval (JevBench-public 231)
3. If parity at epoch 2 → pivot to FALCON backbone
4. Toloka distillation for larger model
5. TIGER integration for computer-use

## Timeline

| Time | Action |
|---|---|
| 02:50 UTC | Sprint started, research complete |
| 02:55 UTC | Data collection (EAGLE, TITAN, GEM) |
| 03:10 UTC | Core code scaffolded (6 modules) |
| 03:25 UTC | CPU smoke test green |
| 03:30 UTC | Codename lock applied |
| 03:35 UTC | TIGER integration |
| 03:40 UTC | Validation gates added |
| 03:50 UTC | Critical bugs fixed |
| 03:55 UTC | Kaggle dataset uploaded |
| 04:00 UTC | Training notebook ready |

## Session: v11 training + full eval + VEDA 1.0 plan (Sep 27)

### Training (Kaggle 2xT4, sravan830/veda-train-v11)
- Mixture v2: 136,398 train (EAGLE 77,898 + TITAN 58,180 + GEM 320), deduped,
  cal zero-overlap. No option shuffle (defect, found later).
- Double-main template bug ran training TWICE (~5 GPU-h wasted; fix in watch.sh).
- Run1: loss 0.2872 / cal-brier 0.0796. Run2 final: loss 0.3108 / cal-brier 0.0880
  (mild overfit onset at 4 effective epochs). Session 12115s.
- v10 died disk-full (per-100-batch checkpoints); policy now rolling latest.pt + 2-file window.

### Evaluation (measured, single seed, ep1 shipped)
- Internal cal (4,407, deduped): ep0 84.5%/0.170, ep1 90.6%/0.087.
- JudgeBench-620: 47.4%. RewardBench-2985: 52.1%. SST-2 49%, Enron 50%, BoolQ 42%,
  SST-5 35%, deepset 60%, Banking77-77way 13.5%.
- NanoJev-gold 20.1%, teacher-agree 36.7%, BFCL-selection k=5 73.4%.
- T4 speed: p50 43.6ms batch-1 (target ≤5ms missed); q/s flat ~25.
- Position bias: 55.3% gold-at-0 in mixture (TITAN binary 76.6%); reversal 79→55%.
- Kaggle SaveKernel throttled (429/409 storm); manual browser runs used.
- HF sravan001/veda-v11: weights+card+tokenizer uploaded, set PRIVATE pending benchmarks.

### Frozen for v12 (VEDA-1.0-PLAN.md Appendices A-D)
- Benchmark spine, 30-mistake audit, mixture v4 list, language downgrade rule.
- Branch veda-1.0 opened for all v12 work; main holds the v11 record.
