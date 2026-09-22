# VEDA Knowledge File v1 — competitors, strategies, data (2026-09-22)

Bookmark of everything researched before building. Sources: TypeSafe docs,
Laya repo+weights (9.4k★), Zefan-Cai/Open-Jev repo+data+JevBench report,
openjev/openjev (HF), jeff, openjev-sglang, SiliconLabAI/OpenJev,
razorback16/openjev, mrjev.com reviews, OSWorld/WebArena/ScreenSpot literature.

## 1. Competitor map

| System | Arch | Size | Latency | Open? | Key idea |
|---|---|---|---|---|---|
| TypeSafe Jev 1.13 | closed | frontier | 236–276ms | No (API $0.042/MTok) | Parallel typed eval, calibrated confidence |
| Laya (+multilingual, +typed) | ModernBERT-large/mmBERT + 2-layer head, [MASK] markers | 421M/322M | 33ms T4 | Yes, Apache-2.0 | One pass over Q sequences, post-hoc temp buckets, script router |
| Zefan-Cai Open-Jev 2B/9B/(27B) | Frozen Qwen decoder + LoRA + Yes−No-init scalar head | 2B/9B | 85–1016ms | Weights+data open, honest docs | Per-candidate prompts, fitted temperature, JevBench audited |
| openjev/openjev (HF org) | Decision model, first-output-position readout | ? (26B diffusion lineage in razorback variant) | 80ms text / 210ms web (H100) | Weights CC BY-NC, helper Apache-2.0 | 52-option groups + finals (hierarchical!), fixed calibration, DOM+JSON+screenshots, element picking |
| jeff (LlamaIndex) | GLiFormer 400M encoder, zero-shot | 400M | CPU-servable | Open | One-pass label scoring, ONNX, candid about reasoning gap |
| openjev-sglang | Qwen3.6-35B-A3B on SGLang | 35B-A3B | B200 required | No license! | Prefix-cache state once + N+1 one-token readouts, entropy confidence (uncalibrated) |
| SiliconLabAI/OpenJev | TS orchestration, any LLM micro-scorers | — | ~620ms (9 calls) | No license! | Parallel micro-scorers + logit→softmax; interface only, no weights |
| razorback16/openjev | DiffusionGemma 26B-A4B via vLLM, one-step read | 26B (4B active) | Big NVIDIA GPU | Apache-2.0 | Structured canvas read, images |
| Codiv | hosted open System-One models | — | hosted | Open weights | Free-tier hosted inference |

Reviews/benchmarks: mrjev.com (compatibility checks, threshold guides),
jevbench (fstandhartinger, 534 tasks / 231 public), AbdelStark + nibzard
third-party Jev latency (236–276ms p50).

## 2. Laya deep-dive + problems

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

## 3. OpenJev (Zefan-Cai) deep-dive + problems

Arch: frozen decoder + LoRA(q/k/v/o) + scalar head init from Yes−No embedding
difference; last-token hidden per candidate prompt → scalar; softmax +
fitted temperature. Honest audited docs; 148k-row frozen mixture; JevBench
public 231 tasks: 2B 64.9% / 9B 77.5% / Jev 86.6% / Luna 89.2% / Astra 100%.

Training data (CC0!): 79.1k train + 4.67k calibration + val/test/ood with
control_latents (ambiguity/churn/frustration as first-class latents; targets
derived from latents — the honest-calibration engine).

Problems:
- P0: one forward pass PER CANDIDATE → 1015ms at 32 candidates; decoder tax
  for a classification job.
- P0: calibration is one fitted scalar, not trained.
- P1: hard tier wall (2B 46/111, 9B 66/111) — broad reasoning scales with
  size+data; small models need teachers, not just more rows.
- P1: 27B run unproven; prefix-cache experimental (tolerance failures).

## 4. What the others teach (steal these)

- openjev/openjev: 52-option groups + finals = hierarchy that works;
  first-position readout; fixed calibration; multimodal element picking;
  FP8 ≈ lossless (+0.17). (Weights NC-licensed: learn, don't ship.)
- jeff: 400M encoder zero-shot on CPU is viable; ONNX path; candid evals.
- openjev-sglang: prefix-cache state once + one-token readouts (N+1 calls);
  entropy≠calibration (don't copy); needs B200 (don't copy the scale).
- SiliconLabAI: parallel micro-scorer decomposition as a PROTOTYPING pattern.
- mrjev: compatibility-check discipline (SDK unmodified) + threshold guides.

## 5. CUA benchmarks to target

OSWorld (23→51% SOTA range with grounding), OSWorld-G (564 grounding),
WindowsAgentArena, WebArena (+Verified fork), ScreenSpot-v2/Pro (zero-shot
grounding — eval only), Mind2Web (2k real-site tasks), OSWorld2.0
(long-horizon). Our a11y/DOM/shell shards map to OSWorld/WebArena/Mind2Web;
Jedi-3B/7B (Apache-2.0) are grounding teachers; ScreenSpot stays eval-only.

## 6. Training data inventory (licensed, usable)

- OpenJev CC0: 79.1k train + 4.67k cal (control latents) — calibration core.
- Ours: 380 seed + 60 hardneg (computer-use/agentic unique).
- xLAM-60k CC-BY-4.0 (gated, HAVE IT): real executable tool schemas.
- UltraFeedback MIT (Verbalized Calibration slice), ScreenSpot Apache-2.0
  (eval), HelpSteer2 CC-BY-4.0, Nectar Apache-2.0, Mind2Web (terms-check),
  Jedi Apache-2.0 (needs vision head first).
- Rule: train on generated equivalents for benchmark tasks; evaluate on the
  real benchmarks; JevBench-public 231 for final measurement only.

## 7. Strategy synthesis → VEDA-2 (frontier, fast, parallel, best)

Copy: RLCD proper-score training (Laya) + control latents (OpenJev) +
hierarchy groups+finals (openjev/openjev) + prefix-cache-once (sglang) +
honest audited evals (Zefan-Cai) + CPU story (jeff).
Reinvent: shared state encoding (O(S+slots), nobody does this) +
learned calibration heads (never uncalibrated-by-default) +
cascade-native serving (trained abstain threshold) + verification head
(execution-matched RLVR) + learned router (no heuristic dispatch).
Result targets: accuracy #1 table (PLAN.md), ≤5ms single / ≤1.5ms amortized,
computer-use SOTA via grounding pointer + our unique data.
