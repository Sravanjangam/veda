# VEDA 1.0 — End-to-End Implementation Plan

Frozen spec + full history. Status: training complete (v11), benchmarks in progress,
warm-start v12 planned. HF release private until benchmarks complete.

## 1. Objective

Build VEDA: a parallel System-One decision model that beats Jev and Laya on accuracy
benchmarks at 20x efficiency (targets until measured), with best-in-class
computer-use/tool-calling capabilities. First measured model, then iterate.

## 2. Architecture (as built, veda/model.py)

- Backbone: ModernBERT-base, 149,754,243 params, fully fine-tuned.
- Single-sequence packing (veda/pack.py): `[CLS] state [SEP] Q-opts [MASK]... [SEP]`.
  State encoded ONCE: O(S+slots) vs Laya-style O(QxS).
- Marker pooling: one scalar score per option from a 2-layer head; softmax per
  question. No generation; fixed compute per decision (~129ms CPU, single-digit ms T4 target).
- Learned per-slot temperature (temp_head): calibration trained via Brier term,
  not post-hoc buckets.
- Abstain head: wired, untrained (Stage 2+).
- Loss: soft-CE + Brier + RPS(ordinal) + KL trust region (veda/train.py).
- NOT built yet: in-graph hierarchy (shortlist->decide), cascade threshold training,
  verification head, control latents, 40M fast tier, vision encoder, 1000+ marker
  budget (64 cap), >512 training context.

## 3. Codename map (copyright-safe; real names never appear in code/docs)

EAGLE=Open-Jev data | TITAN=xLAM-60k tool-calling | FALCON=NanoJev teacher |
SHADOW=Aguvis grounding | GEM=own 380 seeds | TIGER=TryCua/CUA computer-use |
LYNX=Laya | PRISM=JevBench eval.

## 4. Data inventory (all verified on disk or HF)

### 4.1 On-disk training rows (mixable)
| Source | Location | Rows | Content |
|---|---|---|---|
| EAGLE train | external/eagle/train/ | 79,116 | Agent decisions (choice/score/noul), CC0 |
| EAGLE calibration | external/eagle/calibration/ | 4,672 | Held-out split |
| EAGLE validation | external/eagle/validation/ | 3,723 | Reserved clean eval, never train |
| TITAN | external/titan.json | 60,000 | Tool-calling (query/tools/answers), CC-BY-4.0 |
| GEM seeds | shards/ (19 files) | 380 | Hand-crafted, 19 domains |
| FALCON predictions | external/falcon-weights/*.jsonl | 9,577 | Teacher soft probs, game-domain, NO state text (parked) |
| NanoJev unified hard/soft train | external/nanojev-data/unified/*/train.jsonl | 21,796 | State + questions + Jev-API native_probs teacher |
| NanoJev stages/benchmark/prep | external/nanojev-data (other splits) | ~12,000 | Staged variants, eval splits |

### 4.2 Model weights (teachers/baselines, not rows)
| Source | Location | Size |
|---|---|---|
| NANOJEV local_atomic best | external/nanojev-weights/.../best.safetensors | 2.4GB |
| TIGER S1 head (706K) | external/tiger-s1/ | 2.8MB |
| open-jev head + config | external/openjev-model/ | head.safetensors + configs |

### 4.3 HF-pulled (verified live)
JudgeLM-100K: 99,647 train + 5,000 val scored pairs (external/judgelm/).
JudgeBench 620, RewardBench 2,985, MT-bench-human 3.3K (eval).
P1 suite: Banking77 3,076, SST-2 872, Enron 2,000, BoolQ 3,270, SST-5 2,210, deepset 662.
AG News: unpullable (legacy script vs HF client); marked NOT_RUN.
Pending pulls: Prometheus Feedback-Collection, WebLINX/Mind2Web text slices, BFCL (eval).

### 4.4 Mixture history
- v1 (v9训练): 28,320 train (20K EAGLE + 8K TITAN + 320 GEM) + 4,672 cal. No dedupe.
- v2 (v10/v11): 136,398 train (77,898 EAGLE + 58,180 TITAN + 320 GEM), exact (state,question)
  dedupe (3,038 dropped), cal zero-overlap. NO option shuffle (defect).
- v3 (built, not trained): 146,048 train (+9,650 NanoJev-hard; soft arm deduped as
  same-state twin), global option shuffle applied. TITAN k=2 gold-at-0 76.7%
  anomaly under investigation (mapping verified 100% correct; mechanism open).

## 5. Training history (Kaggle 2xT4)

v1-v8: failed iterations (private-repo clone, grad_fn detach, triple-quote kernel bug,
no-marker crash, criteria KeyError, shape mismatch). v9: first success, 97 min,
cal-brier 0.1550, checkpoints ep0-ep3. v10: disk-full death (per-100-batch checkpoints
ate 20GB). v11: 136K rows, disk-safe policy, double-main template bug ran training
TWICE (run1: loss 0.2872/brier 0.0796; run2 final: loss 0.3108/brier 0.0880 — mild
overfit onset at 4 effective epochs). Total session 12115s. No v12 training yet (gate).

## 6. Benchmark spine (frozen)

Headline = public batteries (same datasets competitors publish on). Internal = supporting.
Laya column in every table. Evidence tags only: [measured] / [published] / [unverified].
P1: Banking77, SST-2, Enron, BoolQ, SST-5, deepset (+gating curves each).
Judge: JudgeBench + RewardBench (order-shuffled). Calibration: Brier/ECE/NLL/reliability.
Robustness: 20x option-order reversal. Speed: T4 p50/p95 @1/16/64, throughput, VRAM.
Typed decisions: internal cal + pairs (Laya 0.766 reference).
Eval-only quarantine: JudgeBench, RewardBench, PRISM/JevBench-231, EAGLE-val, BFCL (to pull).

## 7. Results so far (raw, single seed)

| Benchmark | VEDA-v11 | Reference |
|---|---|---|
| Internal cal ep0 (4,407) | 84.5% / Brier 0.170 | — |
| Internal cal ep1 (4,407) | 90.6% / Brier 0.087 | Laya typed 0.766 (in-family ✅ ahead) |
| Train cal-Brier | 0.088 (run2), 0.0796 (run1) | v9 0.155 |
| JudgeBench (620) | 47.4% / Brier 0.62 | chance 50% |
| RewardBench (2,985) | 52.1% / Brier 0.59 | chance 50% |
| SST-2 | ~49% | Jev 95.7% |
| Banking77 77-way | 13.8% (CPU) | Jev 76-80 / Laya 0.425 / open-jev 0.916 |
| Order reversal (cal, n=58) | 79.3% fwd → 55.2% rev | position bias confirmed |
| Training decisions | 146,674 (5x Laya's ~30K) at 149M params (1/3 Laya's 421M) | — |

## 8. The 30 mistakes (frozen audit)

Data (1-10): v9 under-dose 28K/147K; never shuffled options; no pairwise rows; no
long-context rows; ignored 111K rows; TITAN ratio by feel; NanoJev pulled post-training;
no held-out tool set; English-only silent; zero vision pixels while claiming computer-use.
Training (11-16): blind training; double-main burned ~5 GPU-h; 2 thin epochs; v10 disk
blowup; no LR validation; ratios without ablation.
Evaluation (17-22): reported leaked 90.6% pre-check; trusted n=100 samples; chased internal
over external; fake citations survived review twice; no robustness probe until failure;
speed as estimates.
Process (23-30): nine stillborn kernels pre-validation; 5x validation only after failures;
scratch re-pushes pre-resume; Kaggle push storm into 429/409 blockade; dataset
delete/recreate poisoning bindings; 3x flaky 571MB downloads vs browser-first; scope
bloat from pasted roadmaps twice; "computer-use model" claim without vision/grounding.

## 9. Core diagnosis (ranked, evidence-linked)

1. DATA (~70%): position bias (55.3% gold-at-0; TITAN binary 76.6%), no pairwise
   supervision (JudgeBench 47%), options-Seen ≤16 (Banking77 13.8%), 512 ceiling,
   English-only, no pixels. Proof it's data not capacity: internal 84-90% (can learn)
   vs external ~50% (distribution doesn't transfer).
2. ARCHITECTURE (~20%): flat head (no hierarchy), 64-marker cap, no vision encoder,
   abstain/verification heads untrained.
3. PROTOCOL (~10%): blind training, thin epochs, double-main waste.

## 10. VEDA 1.0 forward plan (locked spec)

- Warm-start from veda-v11.pt (weights kept, fresh optimizer, LR re-warmup,
  KL-to-v11 trust region = distillation, not from-scratch).
- Mixture v4 (~200K): EAGLE-full + TITAN-full + GEM + NanoJev hard/soft + JudgeLM-100K
  + Prometheus Feedback + pref-700K capped + WebLINX/Mind2Web TEXT slices +
  MT-bench-human to cal. Global shuffle (mechanism re-verified first), exact dedupe,
  zero cal overlap.
- Training: proper-score RLCD continued, 2 epochs, resume-linked sessions (quota ~4h left).
- 1000+ parallel v2 head: marker budget to 1024, chunked packing + prefix-cached state,
  hierarchical shortlist->decide. Design center: 1,000-row sheets in one launch.
- Vision staged: A=text-UI decisions now (no encoder change); B=coordinate grounding head
  + screenshot encoder on ScreenSpot/Aguvis with grounding-eval gate. No browser-use
  claims before Stage B.
- Second brain (Toloka): Qwen-8b SFT on conversation-formatted decision supervision
  (EAGLE + NanoJev + JudgeLM). Requires TOLOKA_API_KEY + funded team + base-model pick.
  Toloka catalog is Qwen-only; ModernBERT impossible there.
- Benchmarks: spine above (unchanged anchors); BFCL-external tool calling; WebLINX-text
  computer-use proxy; T4 speed (all estimates to measured); JudgeBench/RB re-run must move.
- Language rule: "20x", "#1", "beat Laya/Jev" are TARGETS until a public number earns them.
  Product language: "decision layer for computer-use agents", never "computer-use model".

## 11. Publication checklist (HF private until complete)

release/veda-v11.pt + config + tokenizer + training_summary (frozen). metrics/ JSON+CSV
per suite, raw-first, seeds recorded. Scoreboard with three evidence tags. Repro scripts
(eval_external.py, eval_p1.py, eval kernels). License pass: EAGLE CC0, TITAN CC-BY-4.0
attribution, GEM own, ModernBERT backbone terms, FALCON MIT note. Model card states:
decision layer, English-first, no vision, 77-option behavior, OOD honesty gap,
position-bias finding + prescribed fix.

## 12. Infra notes (scar tissue, do not repeat)

Kaggle: 2-slot GPU limit; SaveKernel 429s after push storms (cooldown ~1h); private
datasets flakily mount for API-pushed kernels (HF-fallback loader in all kernels);
20GB working-disk limit (rolling latest.pt + 2-file window; --no-cache-dir pip);
kernels run train code twice if both guards present (strip before append).
Local: no training/model compute on CPU (user rule); CPU = file ops only.

## Appendix A — Full Brief: benchmark master list (frozen reference)

### A.1 Jev, TypeSafe (JevBench + 3 independent benches, Sep 2026)
| # | Category | Dataset | Jev | Priority |
|---|---|---|---|---|
| 1 | Intent 77-way | Banking77 test | 76–80% | anchor |
| 2 | Intent 8-way | Banking77 subset | 83.8% | anchor |
| 3 | Topic | AG News | 91.3% | high |
| 4 | Sentiment | SST-2 | 95.7% | high |
| 5 | Spam | Enron | 98.7% | high |
| 6 | Injection detection | deepset-400 | 87.0% | high |
| 7 | Injection gate | InjecAgent-1105 | P/R 100% | frontier |
| 8 | Rerank | BEIR SciFact-900 | MRR 0.843 | frontier |
| 9 | Tool routing | MetaTool-199 | 96.5% | frontier |
| 10 | Tool relevance | BFCL-1140 | 77.0% | frontier |
| 11 | Skill routing | SkillRetBench-501 | R@1 75.8% | frontier |
| 12 | Shell safety | 130 cmds | 100/98.2% | frontier |
| 13 | Reward | RewardBench | 92.2% | done (we: 52%) |
| 14 | Factuality | HaluEval | 87.5% | frontier |
| 15 | Judge pairs | JudgeBench | contested | done (we: 47%) |
| 16 | Gating curves | coverage@conf | 92.2%@66%@0.90 | signature |
| 17 | Cascade | Jev→frontier cost | ~27% of frontier $ | signature |
| 18 | Latency/cost | per-call | 127–335ms / ~$0.05 per 1K | efficiency |

### A.2 Laya (verified: 3 numbers only)
typed-decisions 0.766 | Banking77 0.425 | raw ECE 0.213.
Everything else attributed to Laya anywhere is unsourced.

### A.3 Open-Jev, rAVEUK (public card, rerunnable)
banking77 0.916 | boolq 0.879 | sst5 0.599/MAE 0.51 |
in-domain 0.854/Brier 0.213/ECE 0.022 | OOD 0.690. P1 mirrors this battery.

### A.4 Ranking evidence (why data > architecture > protocol)
Internal 84–90% proves the architecture can learn; external ~50% proves the
distribution doesn't transfer. When in-family works and out-of-family fails at
chance, that's data, not capacity. A 149M model doesn't need to be bigger —
it needs to see the right things.

### A.5 Data sweep (verified live on HF; likes at time of search)
Sectors: Cleanlab/banking-intent, finance-sentiment sets (thin); P1 six already
cover judged sectors. Gap is judgment-shaped rows, not sectors.
Tool-calling: Salesforce/xlam-function-calling-60k EXISTS (de-dupe vs TITAN before
use) | argilla/apigen-function-calling | ToolBench mirrors | BFCL leaderboard repo.
UI/computer-use: osunlp/Mind2Web (132) + Multimodal + Online | McGill-NLP/WebLINX (65) |
xlangai/aguvis-stage1/stage2 | bevaya/ScreenSpot, OS-Copilot/ScreenSpot-v2,
likaixin/ScreenSpot-Pro | AssistantBench | webarena-x/webarena-infinity-trajectories |
cua-lite SFT corpora.
Phasing insight: Mind2Web/WebLINX carry DOM/HTML + a11y text — text states with ZERO
architecture change (Stage A). Screenshots + coordinates need a grounding head (Stage B).

### A.6 1000+ parallel design center (v2 head, same backbone)
Marker budget 64→1024; chunked packing across sequences with prefix-cached state
encoding (PLAN's prefix-cache-once, finally implemented); hierarchical
shortlist→decide (the Banking77 fix). Design center: a 1,000-row sheet = 1,000
parallel decisions in one launch, amortized ≤1.5ms each (target until measured).

### A.7 Immediate next actions (frozen order)
1. TITAN-shuffle baseline test (unblocks trusting v4's shuffle).
2. Pull JudgeLM-100K + Prometheus Feedback + WebLINX/Mind2Web-text; measure, convert, validate.
3. Build + validate mixture v4; verify gold uniformity per-k before upload.
4. v12 warm-start kernel (double-main fixed, epochs=2, resume-linked), split across quota.
5. Scoreboard assembly in parallel (Laya column intact, three evidence tags).

## Appendix B — End-to-end issue map (from measured benchmarks, Sep 23)

Each failure → mechanism (measured, not guessed) → fixing iteration item.

| # | Failure [M] | Mechanism | Fix → iteration |
|---|---|---|---|
| 1 | JudgeBench 47%, RB 52% | zero pairwise training rows; 512 truncates long responses; position prior dominates novel templates | JudgeLM scored pairs + 1024 ctx + shuffle → v4 mixture |
| 2 | Banking77 13.5% | never saw >16 options (train max 16, avg 3.8); flat head, no hierarchy | hierarchical shortlist→decide (v2 head, needs training); more data alone will NOT fix 77-way |
| 3 | SST-2/Enron ~50% | novel template + first-option fallback (probe-proven) | shuffle + JudgeLM template diversity → v4 |
| 4 | BoolQ 42% | reasoning + position prior; passage phrasing unseen | same as #3 |
| 5 | SST-5 35% | unseen ordinal scales (open-jev reports same weakness: 0.45 OOD) | JudgeLM score-gap rows exercise RPS head → v4 |
| 6 | deepset 60% (best external) | binary + short text = closest to training shape | confirms diagnosis: proximity-to-training predicts score |
| 7 | NanoJev shooting 20% | novel game states/phrasing; no game-policy rows in v11 mixture | NanoJev TRAIN rows (same family) → v4; expect biggest mover |
| 8 | BFCL-selection 73% | partial transfer (TITAN); args never trained | selection usable now; full BFCL needs arg-generation head (future) |
| 9 | Speed 43.6ms, flat q/s | per-forward overhead dominates; batching doesn't amortize | profiling pass + prefix-cache + CUDA graphs (investigate, no claim) |
| 10 | Reversal 79→55% | 55.3% gold-at-0 (+76.6% TITAN binary) in mixture | shuffle (mechanism re-verification open: TITAN-path anomaly unresolved) |
| 11 | Run2 Brier uptick | 4 effective epochs too many (double-main bug) | single-run schedule; early-stop on cal-Brier |

Rank for v12: data fixes (#1,3,4,5,7,10) > architecture (#2 hierarchy, #8 args-head later, #9 profiling) > protocol (#11 done via template fix).

## Appendix C — VEDA 1.0 consolidated execution plan

C1. Mixture v4 (cap ~140K rows for quota; priority-ordered): NanoJev hard (10.9K,
Jev-teacher) + JudgeLM scored pairs (~100K→sample to fit) + EAGLE-full + TITAN-full
+ GEM + WebLINX/Mind2Web-text slices + MT-bench-human→cal. Global shuffle (TITAN
mechanism resolved first), exact-dedupe, zero cal overlap. Prometheus/pref-700K
deferred to quota-reset refill.
C2. Warm-start: veda-v11.pt weights, fresh optimizer, LR re-warmup, KL-to-v11 trust
region, double-main fixed, epochs=2, resume-linked (latest.pt + optimizer state).
C3. v2 head (same run if code-ready, else staged): marker budget 64→1024, chunked
packing + prefix-cached state, hierarchical shortlist→decide.
C4. Benchmark gates (unchanged spine): typed public battery, gating/cascade,
BFCL-external, WebLINX-text proxy, T4 speed, JudgeBench/RB re-run (47%/52% must move).
C5. Quota math (measured 1,168 row-epochs/min, 2xT4): 140K x 2ep = 280K ≈ 4.0h ≈
current buffer. Anything bigger waits for weekly reset.
C6. Toloka second brain (parallel track): Qwen-8b SFT on conversation-formatted
EAGLE+NanoJev+JudgeLM. Needs TOLOKA_API_KEY + funded team + base pick.
C7. Publication (HF stays private): release/ + metrics/ + SCOREBOARD.md + repro
scripts + license pass + model card with limitations. Open only on authorization.

## Appendix D — V12 execution plan (go-decision, frozen)

### D.1 Recipe extraction (not the whole food)
Laya: proper-score training under Gaussian logit noise; dense typed questions;
teacher soft targets. (Their post-hoc temp buckets already superseded by our
learned temps.) Open-Jev: Jev-API native_probs teachers (NanoJev hard);
control latents kept as input features; public-battery TRAIN splits included
(rAVEUK precedent; test splits quarantined). Jev (observed): confidence-gated
cascade as product shape; k=5 selection evals (our BFCL-selection matches).

### D.2 Mixture v4-final (~180K rows)
EAGLE-full + TITAN-full trimmed to ~35% + GEM 320 + NanoJev-hard + JudgeLM ~40K
+ jev-playground 4.5K + Prometheus ~12K + jev-bench TRAIN splits of reported
sets (banking77/sst5/boolq/sst2/enron/deepset-train, disclosed) + MT-bench-human
to cal only. Global shuffle (TITAN mechanism resolved first), exact-dedupe,
zero TEST overlap (automatic disqualification if violated).

### D.3 Architecture deltas (warm-start compatible)
1. Marker budget 64→256 (per-slot head is count-agnostic).
2. Gaussian logit noise at train time (Laya RLCD ingredient).
3. Hierarchical shortlist->decide (fresh modules; backbone+head warm) — Banking77 fix.
4. Vision Stage A only: WebLINX/Mind2Web DOM-text rows, no encoder change.
   Screenshot encoder deferred post-v12.
5. 1000-parallel: chunked multi-sequence packing + prefix-cached state.

### D.4 Training run (quota-boxed)
Init veda-v11.pt, fresh optimizer, LR re-warmup, KL-to-v11 trust region,
double-main fixed, epochs=2. Cost ~180Kx2 = 360K row-epochs ≈ 5h vs ~4h buffer:
SPLIT into two resume-linked sessions. Launch via manual browser if API still 429.

### D.5 Benchmark gates
Same public battery (train cousins disclosed), JudgeBench/RB re-run (must move
from 47/52), BFCL-selection (defend 73), v4 spot checks, speed re-measure (43ms
must fall), reversal probe (target 80% same-decision).

## Appendix E — Dense-data doctrine (replaces volume thinking)

Rule: train on valuable rows only. v11 proved 146K rows buy in-family fit but no
generalization; Laya reached 0.766 on ~30K. Volume is not the lever — density is.

### E.1 Mixture v4-dense (~30K rows, every row earns its place)
- NanoJev hard (10.9K, Jev-teacher soft targets) — highest value/row in inventory.
- jev-playground full (4.5K, crisp/weak/contradictory calibration signal).
- JudgeLM scored pairs (~10K sampled, pairwise supervision).
- EAGLE dense slice (~5K, multi-question + ordinal-rich rows only).
- GEM 320 + MT-bench-human to cal (thresholds only).
- EXCLUDED: TITAN bulk (one-hot tool rows taught position bias, not judgment),
  Prometheus bulk (token-heavy, low density), pref-700K (drowns the mixture),
  jev-bench train twins (benchmark hygiene).

### E.2 Full RLCD (ingredients v11 skipped)
Gaussian logit noise at train time; GRPO group-mean baseline in the update
(not just defined); TD(1.0) multi-turn linking where rows support it; soft CE
vs teacher + log/spherical/RPS scoring. Warm-start veda-v11.pt, fresh optimizer,
2 epochs. Cost: ~30K x 2 = 60K row-epochs ≈ under 1 GPU-hour.

### E.3 Speed as engineering (no training)
Profile the 43.6ms T4 single-query; implement prefix-cache-once + true batching;
re-measure p50/p95/throughput. The efficiency claim lives or dies here, and it
is orthogonal to training.

### E.4 What stays from earlier appendices
Benchmark spine, quarantine rules, language downgrade, Toloka second brain,
publication checklist — unchanged. Only the training-data philosophy changed:
valuable rows, faithfully trained, honestly measured.
