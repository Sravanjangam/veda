# Useful Reverse-Engineer Resources — Open Decision Models (vLLM era)

Compiled from live sources. Purpose: steal architecture, training, serving, and
benchmark ideas legitimately (all Apache-2.0 / MIT / open weights).

## 1. vLLM native structured decisions (docs, Oct 2026)

- vLLM serves decision models natively: `/v1/systemone` endpoint, `/classify`,
  `/pooling` readouts. Docs: `docs.vllm.ai/.../structured_decisions_models/`.
- Read strategies: one read per question; first-token label logprobs → softmax.
  Labels must be single tokens.
- Key learning for VEDA: prefix cache + packed state-once is the documented fast
  path. Our 43.6ms must be remeasured against this configuration.

## 2. Decision 3.0 family — vllm-sr/d3* (Apache-2.0, HF)

| Model | Size | Note |
|---|---|---|
| d3-edge | 0.6B | smallest open decision model found |
| d3-lite | 0.8B | — |
| d3-nano | 2B | downloadable teacher candidate |
| d3-mini | 4B | Qwen3.5-class distillation target |
| d3-flash | 9B | joint schema head, one forward pass |
| d3 (27B) | 26B + 0.46B vision | multimodal (text+image+video), Choice/Noul/Score |
| Decision-2.0-Vega-27B | 29B | JevArena 74.0; 71.4ms single-question; 32K ctx |

- Mechanism: answer-code readout — one forward pass per question, softmax over
  option codes at temperature. `decision_config.json` makes vLLM serve it as a
  classifier. Zero generated tokens (`output_tokens: 0`).
- Use for VEDA: teacher distillation source (nano/mini sizes); answer-code readout
  as alternative to our marker head; JevArena as eval.

## 3. Laya recipe (sourced from FRIDA benchmark table)

- `convaiinnovations/laya` on HF (322M multilingual). GitHub repo 404s; weights public.
- Training: LoRA rank-16 on attention (q,k,v,o) + scalar head — 4.7M trainable.
- Objectives: **listwise softmax** (choice/ranking) + **pairwise BCE** (noul).
- FRIDA-table numbers (their mix, not ours): Jev 0.897, FRIDA-823M 0.893,
  Laya 0.559, open-jev-DeBERTa 0.490.
- Take for v12: pairwise-BCE noul objective (we lack it); listwise formulation.

## 4. Von — wfzyx/von (closest existing VEDA analog)

- 395M ModernBERT encoder, Choice/Noul/Score, one forward pass, CPU-served
  (OpenVINO/CUDA/ROCm/MPS), sub-15ms. `/v1/systemone` wire-compatible.
- Confidence gate 0.80 measured (held-out; Choice ≥0.80 keeps 25% @ 92.4%).
- Cascade with Qwen3.5-4B on JevBench-public (cost lever).
- Doom-playing demo: every action = one forward pass over text-rendered state.
- Two warnings they publish that match our findings exactly:
  (a) `judge` without criteria is the weakest path — always pass criteria;
  (b) out-of-domain ranking breaks at any cutoff — only labels + refit fix it.

## 5. open-alternative-jev — ikermoel (Qwen-based)

- Packed (state-once) vs separate (per-question) modes on HF + vLLM backends.
- Measured: packed wins 2.5x on Transformers; separate wins on vLLM (prefix cache).
- Backends agree 99.8% (separate mode). Qwen3.6-27B zero-shot: 73.7% / ECE 0.020.
- **`permutations=2`**: ask both option orders, average probabilities — measured
  position-bias cancellation. Adopt for both training (our shuffle) and eval.

## 6. FRIDA-Decisions — ai-forever (823M encoder)

- Choice/score/noul/**ranking** (margin + distribution per candidate).
- Serving: ~60 req/s on RTX 5060 Ti via vLLM prefix cache; CPU/ONNX/MLX builds.
- Ranking head type (margins) is a head design we don't have — candidate v2 addition.

## 7. DiffusionGemma-as-Jev (vLLM PR #57250)

- Structured reads on DiffusionGemma-26B-A4B: fixed answer slots in diffusion
  canvas, one parallel denoise pass → distribution per slot.
- Relevance: proves parallel-slot decisions work outside autoregressive models;
  entropy-gated re-reads (reread only uncertain slots) mirror our cascade idea.

## 8. New public benchmarks

| Benchmark | Size | Use |
|---|---|---|
| LocalLLaMA/typed-decisions | 400 cases × 5 questions, teacher gold | Public typed-decisions battery (replaces Laya's missing dataset) |
| JevArena (vLLM Semantic Router) | frozen prompts, macro-F1 over 15 human tasks | Cross-lab comparison |
| Luni/laya-jev-benchmark | third-party table | Verify our Laya reproductions |
| FRIDA razvilka mix | per-request filtering task | Throughput + filtering reference |
| soyrsoyr/jev-playground-rlcd-v0 | 4.5K train (already pulled) | Calibration SFT with exact reference distributions |

## 9. GhostScientist/jev-decisions (v1/v2, +MLX/GGUF)

Small open Jev-shaped checkpoints (v1/v2, 4-bit MLX + GGUF variants) — edge-deployment
reference if VEDA ever needs sub-1B packaging.

## 10. What VEDA takes from each (v12 mapping)

| Source | Takeaway | Lands in |
|---|---|---|
| Decision 3.0 | answer-code readout idea; nano/mini as teachers | v2 head study; distillation |
| Laya recipe | pairwise-BCE noul; listwise choice | loss (v12) |
| Von | confidence-gate methodology; criteria-always rule; CPU story | eval + serving |
| open-alternative-jev | permutations=2 both-orders averaging | train shuffle + eval protocol |
| FRIDA | ranking margins; prefix-cache serving numbers | v2 heads; speed work |
| vLLM docs | packed+prefix-cache fast path | speed re-measure |
| LocalLLaMA/JevArena | public typed-decision batteries | benchmark spine (new rows) |
