# VEDA Final Plan v3 (LOCKED: 15 hours, 2026-09-22)

Laya did it in ~15h; we match that with more intelligence by saving time
everywhere: downloads run during code port (parallel), weights pre-fetch
during training, temperature fit piggybacks eval prep, adapt Laya bench
scripts instead of rewriting, single mixed run (no ablations), hard stops
per step. Progress tracked in TRACKING.md — every change logged with
timestamp + artifact + SHA.

Goal: parallel System-One decision maker — all questions/actions/tools in
one forward pass; #1 accuracy on every published number; 20× efficiency;
best open computer-use model. Background: KNOWLEDGE.md. Targets: PLAN.md.

## Locked decisions

- Backbone: ModernBERT-base (149M); cascade fast tier later (~40M class).
  Multilingual stage 2. English first.
- Data: OpenJev CC0 79.1k + ours 380 + xLAM-60k (in repo) + teacher-ensemble
  relabel. JevBench-public 231 = measurement only.
- Method: RLCD (proper scores, GRPO baseline) + control latents + hierarchy
  + learned calibration + cascade + verification head.
- Rules: epoch-2 parity gate (else pivot backbone); numbers raw first,
  fitted second; zero benchmark-train contamination.

## 15-hour locked timeline (sprint clock starts at Step 0)

| Clock | Step | Hard stop |
|---|---|---|
| H0–0.5 | Step 0 prereqs + tracking live + downloads kicked off | no GPU quota → don't start |
| H0.5–2.5 | Step 1 mixture + Step 2 recipe port (parallel tracks) | mixture must parse |
| H2.5–3 | Step 3 CPU smoke | loss must fall |
| H3–8 | Step 4 Kaggle train (weights pre-fetched during run) | epoch-2 parity or pivot |
| H8–9 | Step 5 temp fit (+ eval prep in parallel) | fitted ECE ≤ raw − 30% |
| H9–12 | Step 6 same-harness eval | numbers table or documented miss |
| H12–15 | Buffer: hierarchy prototype + JevBench-public + publish prep | spend only on highest-leverage gap |

## 10-step workflow (follow in order; bookmark each step's artifact)

### Step 0 — Prereqs (30 min, human)
Kaggle account with GPU quota verified, HF_TOKEN ready, teacher API budget
($200–500) approved, xLAM terms accepted (done: file in repo).
Artifact: `notes/prereqs.md` (quota screenshots). Abort if: no GPU quota.

### Step 1 — Data assembly (H0–2)
Pull OpenJev train+calibration; convert xLAM rows + our 380 to one schema;
freeze eval holdouts with SHA-256 manifests.
Tech: `datasets` + parquet. Why best: one trainer, zero glue; contamination
impossible by construction.
Artifact: `data/mixture/` + `data/MANIFEST`. Gate: everything parses.

### Step 2 — Recipe port (H2–4)
Laya RLCD loop → ModernBERT-base + single-sequence parallel head (state once,
all slots in one pass). O(S + slots), not O(slots × S).
Tech: PyTorch + HF Transformers + fp16.
Artifact: `veda/` code + config. Gate: code review pass.

### Step 3 — CPU smoke (H4)
Random-weight forward/backward on CPU; overfit-batch test (loss must fall);
per-component timing table (tokenizer, H2D, forward, heads, post).
Tech: CPU torch. Why: catches architecture bugs in minutes, zero GPU burn.
Artifact: `notes/smoke.md` (loss curve + ms table). Abort if: loss flat.

### Step 4 — Kaggle training (H4–9)
4 epochs 2×T4: soft-CE on teacher distributions + proper-score RLCD
(log + spherical + RPS) + REINFORCE/group baseline + control-latent
weighting. Checkpoint every epoch.
Tech: Kaggle 2×T4, fp16, grad checkpointing.
Artifact: checkpoints + `notes/train.md` (loss/ECE curves).
Abort if: NaN loss; raw ECE rises 2 epochs; below-parity at epoch 2
→ pivot to ModernBERT-large, no debate.

### Step 5 — Temperature fit (H9)
Per-(type, option-count) temperatures on held-out calibration split only
(L-BFGS on NLL, backbone frozen).
Artifact: `notes/calibration.md` (raw vs fitted ECE).
Gate: fitted ECE ≤ raw ECE − 30%.

### Step 6 — Same-harness eval (H9–12)
Frozen splits, fixed seeds, byte-identical questions: typed-decisions,
AG News, DAIR, Banking77, SST-5, ScreenSpot-zero-shot, T4 p50 latency.
Tech: adapted Laya bench scripts + JevBench-public runner.
Artifact: `notes/eval.md` (numbers table vs Laya/Jev).
Gate: parity-grade accuracy + ~10–15ms latency, or documented miss + cause.

### Step 7 — Hierarchy + teachers (week 2)
Shortlist→decide heads end-to-end (Banking77 weapon); frontier-ensemble
relabel of our data (soft-accuracy weapon).
Artifact: v2 checkpoint + `notes/eval-v2.md`.
Gates: Banking77 ≥0.85, soft-acc ≥0.58.

### Step 8 — Distill + cascade + serve (week 2)
Distill to ~40M tier (KL on distributions); trained abstain head gates
escalation; cache layers; INT8 path; batched server.
Artifact: serving stack + `notes/latency.md` (p50, amortized, $/1k decisions).
Gate: amortized ≤1.5ms, cost 20× below Jev meter.

### Step 9 — Computer-use grounding (week 2, parallel with 7–8)
Pointer head on GUI/DOM/shell shards + hard negatives; verify vs
ScreenSpot-zero-shot + OSWorld-style tasks; verification head → RLVR.
Artifact: `notes/cua.md`. Gate: grounding accuracy + task success reported.

### Step 10 — Publish (week 2 end)
Frozen numbers (raw + fitted), latency traces, model + data cards, release.
Second-party re-run if possible (audit trail).
Artifact: public release. Gate: every claim has an artifact, or it is cut.

## Training engine spec (steps 4–7)

Loss = soft-CE(teacher distributions) + proper-score RLCD + RPS(ordinal) +
KL(prev checkpoint). No hard labels in the loop. Exploration: Gaussian logit
noise, group-mean baseline, TD(1.0) multi-turn. Calibration: temperature +
abstain as trained outputs, Brier/ECE checked every epoch.

## Budget

Teacher API $200–500. ~100–200 paid GPU-hours for hierarchy + sweeps.
Free Kaggle covers the sprint.
