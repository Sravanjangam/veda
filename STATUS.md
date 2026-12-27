# VEDA status

The recommended [checkpoint](https://github.com/Sravanjangam/veda/releases/download/checkpoints/ep1.pt) is the model used in the [evaluation](README.md#evaluation). See [download and inference instructions](README.md#checkpoints) for all four snapshots.

| Measurement | Result |
|---|---:|
| Internal decision accuracy | 90.6% |
| JudgeBench accuracy | 47.42% |
| RewardBench accuracy | 52.09% |
| Custom BFCL selection accuracy | 73.43% |
| Median latency on Tesla T4, batch size 1 | 43.61 ms |

The BFCL exercise includes a shortcut in the answer choices. Accuracy also varies with option order. See the [evaluation notes](README.md#tool-selection-and-response-quality) before interpreting these scores.
