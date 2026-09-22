# VEDA

Parallel System-One Decision Model — faster, better, cheaper than LYNNX/EAGLE.

## Codename legend

| Codename | What |
|---|---|
| **LYNX** | Architecture to beat (ModernBERT-large, 421M) |
| **EAGLE** | Teacher data + calibration (79k CC0) |
| **FALCON** | Teacher distillation (0.6B, MIT) |
| **TITAN** | Tool-calling data (60k, CC-BY-4.0) |
| **SHADOW** | Desktop grounding data |
| **GEM** | Our 380 internal seeds |
| **PRISM** | Final eval benchmark |
| **TIGER** | Computer-use runtime |

## Quickstart

```bash
pip install -e .
python -m veda.tests.test_smoke   # CPU smoke test
python -m veda.train_kaggle.py --data external/ --out output/  # GPU training
```

## Architecture

Shared-encoder parallel decision: one forward pass yields all distributions.
No per-question state re-encoding. Learned calibration heads. Cascade-native.
