# Jev-Class Builders Worldwide (research sprint)

Builders with shipped weights/pipelines, not press releases. All open unless noted.

## Tier 1 — Full stacks (train + calibrate + serve)

| Builder | Size | License | Signature |
|---|---|---|---|
| vLLM Semantic Router Decision 2.0/3.0 | 0.6B–27B | Apache-2.0 | Answer-code readout; JevArena 74.0 (Vega-27B); native `/v1/systemone` |
| Jebadiah | 4B/9B/27B Qwen | Apache-2.0 | Level with Vega-27B on JevArena (AutoJev-27B 72.1) |
| Decider (Mapika) | 4B, 31B NVFP4 | open | 94.46% arena; Decision Index 64.6 (31B) |
| Winnow | 12B | open | 94.61% arena, near-Jev overall |
| AutoJev | 27B multimodal | open | Full-weight SFT on 73K examples, per-checkpoint provenance |
| SelfJev | Qwen3.5-4B | open | `finetune` + `rlcd` commands; LoRA 1.4%; shared-prefix tree; 16K packing |
| JevForge (zwliJay) | Qwen3.5-0.8B | MIT | End-to-end pipeline; Mind2Web website-disjoint; browser RLCD (grouped sampling + Brier + KL anchor) |
| TianyuCodings/NanoJev | 0.6B Qwen3 | open | unified-games-v1; hard/soft arms; mixture 1/3,1/3,1/6,1/6 |
| open-spark-jev | Qwen3-1.7B SFT start | open | Two RLCD mechanisms; Brier-only reward variant; documented ECE bug story |

## Tier 2 — Small/edge replicas

| Builder | Size | Note |
|---|---|---|
| Laya (convaiinnovations) | 322M–421M | The reference target; recipe below |
| Von (wfzyx) | 395M ModernBERT | Closest to VEDA; sub-15ms CPU |
| Luce | Qwen3-4B LoRA+head | Trains on 12GB card; beats Jev on tickets (91.1 vs 75.1), phishing (97.4 vs 62.6) |
| kev | Qwen2.5 0.6/4/8B | Trains on MacBook |
| minojev | 547K params | From scratch on CPU; maze ECE 0.016 |
| patelvishwa112 | SmolLM-135M | Honest mechanism study: keep lm_head (read logits) vs fresh heads (noise) |
| GhostScientist/jev-decisions | small, MLX/GGUF | Edge packaging reference |
| FRIDA-Decisions | 823M encoder | Ranking head; vLLM prefix-cache serving |
| open-alternative-jev (ikermoel) | Qwen-based | Packed vs separate measured; permutations=2 |
| JEVfire (kikoncuo) | vLLM lib | LM-head single-token scoring + prefix cache; game agents |
| ZimmyGao/openjev-rlcd | paper code (arXiv:2609.38850) | Two-stage calibrate-then-reinforce; GRPO; chaosnli/mmlu_pro/gsm8k_verify |

## Tier 3 — Benchmark runners (numbers, not weights)

| Runner | Coverage |
|---|---|
| JevBench (benchmarkheaven) | 164 open-weight systems, 1,500 decisions each; Intelligence/Cost/Capability scores; Jev 1.13 reference |
| JevArena (theaiautomators) | 13 configs, 7,000+ cases; Jev 95.23%, Winnow 94.61%, Decider 94.46%; Laya leads news-topic slice |
| Jev Decision Index (metatext) | 160 models by score + ECE + p50 latency; d3-27B #1 at 66.3/ECE 0.043 |
| Luni/laya-jev-benchmark | Third-party verification table |
| LocalLLaMA/typed-decisions | 400 cases × 5 questions = 2,000 decisions (the suite Laya's 0.766 comes from) |

## Key strategic facts

- Laya's own fine-tune page: base checkpoints score 0.36/0.35 (near chance) →
  fine-tuned 0.766, above TypeSafe Jev's 0.727 and above the 0.735 teacher
  self-agreement ceiling. Recipe > weights, confirmed by the vendor itself.
- TypeSafe Jev 0.727 on the same 2,000 decisions (their published number).
- Qwen3.5-4B is the community's default training base (SelfJev, Luce, cascade refs).
- 12GB cards train these models (Luce) — Kaggle T4s are sufficient for everything here.
