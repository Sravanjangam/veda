# Repos, Benchmarks & References

## Full training/serving repos

| Repo | What it gives |
|---|---|
| `zwliJay/jev-forge` | End-to-end: synthesize → train+calibrate → evaluate → Jev-compatible serve. Pools final valid token, 2-layer GELU scorer, normalizes only the K logits per question. Mind2Web website-disjoint. RLCD (grouped sampling + Brier + KL anchor). MIT. |
| `ZimmyGao/openjev-rlcd` | arXiv:2609.38850 implementation; stage1 calibrate / stage2 reinforce; GRPO, RFT/STaR; tasks chaosnli/mmlu_pro/gsm8k_verify |
| `abhishek085/open-spark-jev` | Two RLCD mechanisms; Brier-only direct-calibration config with the ECE bug writeup |
| `jwuthri/SelfJev` | `selfjev finetune` + `selfjev rlcd` + `serve`; shared-prefix tree; LoRA on Qwen3.5-4B; full data docs |
| `TianyuCodings/NanoJev` | 0.6B parallel decision model; weights+dataset on HF; hard/soft arms |
| `NandhaKishorM/laya` | Laya source; `laya-train`; benchmark data on `research` branch; PyPI `laya` |
| `vllm-project/semantic-router` | Decision 2.0/3.0/Vela models; Apache-2.0; `/v1/systemone` wire; Jev-compatible |
| `patelvishwa112/jev-system-one-rlcd` | Honest mechanism study: keep `lm_head` read logits (correct) vs fresh heads (noise) |
| `yibie/awesome-jev` | Catalog: Laya, Jebadiah, AutoJev, Luce, kev, minojev, AnyJev, JevForge (calibration-research category) |

## Serving / inference
- **vLLM** structured-output / next-token scoring; **SGLang** `/v1/score` (Avi Chawla's path)
- **JEVfire** (kikoncuo): LM-head single-token scoring + prefix cache; game agents
- **FRIDA-Decisions**: 823M encoder with ranking head; vLLM prefix-cache serving
- **Jebadiah**: standalone server with Jev's `/v1/systemone` wire + playground; llama.cpp GGUF; AINode
- **laya**: `laya.load().predict(state, questions)` single forward pass

## Benchmarks
| Benchmark | Coverage |
|---|---|
| **JevBench** (benchmarkheaven.com) | 164 open-weight systems, 1,500 decisions each; Intelligence / Cost / Capability; Jev 1.13 reference (63.6/54.7/77.1, $0.032) |
| **JevArena** (theaiautomators) | 13 configs, 7,000+ cases; Jev 95.23%, Winnow 94.61%, Decider 94.46%, Nimble 92% |
| **Jev Decision Index** (metatext.io) | 160 models ranked by score+ECE+p50; d3-27B #1 @ 66.3/ECE 0.043/97ms |
| **LocalLLaMA/typed-decisions** | 400 cases × 5 Q = 2,000 decisions; the suite where Laya=0.766 |
| **JevForge S1MB** | 137 benchmarks, zero failed decisions |
| Luni/laya-jev-benchmark | third-party verification |

## Papers
- RLCR — arXiv:2507.16806 — Brier+correctness reward, proper-scoring-rule theory
- Rewarding Doubt — arXiv:2503.02623 (ICLR 2026) — log scoring rule RL reward
- openjev-rlcd — arXiv:2609.38850 — calibrate-then-reinforce
- GRPO overconfidence — Stanford (Bereket & Leskovec) — remove group std normalization
- Gneiting & Raftery 2007 — proper scoring rules (canonical reference)
- Shao et al. 2024 — GRPO

## Key numbers to beat
| Model | JevArena | Decision Index | typed-decisions acc | Notes |
|---|---|---|---|---|
| TypeSafe Jev 1.13 | ref | 57.91 (Sep 28 board) | 0.727 | hosted API |
| vLLM-SR d3-27B | — | 66.3 (#1) | — | Apache-2.0 |
| vLLM-SR Vega-27B (D2.0) | 74.0 | 55.9 | — | Qwen3.8-27B adapter |
| vLLM-SR Kai-0.6B | 48.6 | 13.6 | — | Qwen3-0.6B, 4.9ms |
| AutoJev-27B | 72.1 | — | — | 73K examples, 1 H200 |
| Winnow-12B | 94.61% arena | — | — | Gemma-4-12B |
| Decider-4B | 94.46% arena | 64.6 (31B) | — | |
| Laya (fine-tuned) | — | — | **0.766** | 421M ModernBERT-large |
| ModernBERT-base 149M | — | — | 0.646 | specialist, same benchmark |

**Laya's 421M beats Jev's published 0.727 on typed-decisions with only 1,200 training
cases.** The encoder-class path is proven; VEDA (149M) already measures 0.646-class on the
same benchmark family.
