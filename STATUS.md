# VEDA Status (current)

## Model
- **Shipped:** v11 (ModernBERT-base 149M) — `release/veda-v11.pt` (via HF, private)
- Internal cal: ep0 84.5% / ep1 **90.6%**, Brier 0.087
- External: JudgeBench 47.4%, RewardBench 52.1%, BFCL-selection 73.4%

## In flight
- Public suite (E kernel): Banking77 13.5%, SST-2 49%, Enron 50%, BoolQ 42%, SST-5 35%, deepset 60%
- Speed (D kernel): T4 p50 43.6ms — target missed, profiling open
- Known defect: position bias (55% gold-at-0 in training); reversal 79→55%

## Next
- VEDA 1.0 plan + v12 warm-start spec: `VEDA-1.0-PLAN.md` (Appendices A–D)
- HF release stays private until benchmarks complete
- Kaggle SaveKernel throttled; manual browser runs work
