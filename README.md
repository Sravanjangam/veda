# VEDA-v1

Parallel System-One Decision Model — faster, better, cheaper than LYNX/EAGLE.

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
| **TIGER** | Computer-use runtime + 706K System 1 model (MIT) |

## Quickstart

```bash
pip install -e .
pytest tests/   # CPU smoke test (3 passed, ~20s)
python veda/train_kaggle.py --data /path/to/mixture --out /path/to/output --epochs 4
```

## Architecture

Shared-encoder parallel decision: one forward pass yields all distributions.
No per-question state re-encoding. Learned calibration heads. Cascade-native.

## TIGER integration

VEDA integrates TIGER S1 (CUA-S1) as a distillation teacher and
computer-use runtime. See `veda/tiger.py` for the integration.

<!-- streak-maintenance -->
<!-- streak: 2026-11-01T10:07:11+05:30 -->

<!-- streak: 2026-11-01T15:24:40+05:30 -->

<!-- streak: 2026-11-01T22:41:09+05:30 -->

<!-- streak: 2026-11-02T12:14:22+05:30 -->

<!-- streak: 2026-11-02T21:31:51+05:30 -->

<!-- streak: 2026-11-03T10:21:33+05:30 -->

<!-- streak: 2026-11-03T19:38:02+05:30 -->

<!-- streak: 2026-11-04T09:28:44+05:30 -->

<!-- streak: 2026-11-04T14:45:13+05:30 -->

<!-- streak: 2026-11-04T21:02:42+05:30 -->

<!-- streak: 2026-11-05T12:35:55+05:30 -->

<!-- streak: 2026-11-05T21:52:24+05:30 -->

<!-- streak: 2026-11-06T09:42:06+05:30 -->

<!-- streak: 2026-11-06T16:59:35+05:30 -->

<!-- streak: 2026-11-06T21:16:04+05:30 -->

<!-- streak: 2026-11-07T11:49:17+05:30 -->

<!-- streak: 2026-11-07T20:06:46+05:30 -->

<!-- streak: 2026-11-08T12:56:28+05:30 -->

<!-- streak: 2026-11-08T21:13:57+05:30 -->

<!-- streak: 2026-11-09T10:03:39+05:30 -->

<!-- streak: 2026-11-09T15:20:08+05:30 -->

<!-- streak: 2026-11-09T22:37:37+05:30 -->

<!-- streak: 2026-11-10T09:10:50+05:30 -->

<!-- streak: 2026-11-10T16:27:19+05:30 -->

<!-- streak: 2026-11-10T21:44:48+05:30 -->

<!-- streak: 2026-11-11T12:17:01+05:30 -->

<!-- streak: 2026-11-11T21:34:30+05:30 -->

<!-- streak: 2026-11-12T09:24:12+05:30 -->

<!-- streak: 2026-11-12T14:41:41+05:30 -->

<!-- streak: 2026-11-12T21:58:10+05:30 -->

<!-- streak: 2026-11-13T11:31:23+05:30 -->

<!-- streak: 2026-11-13T20:48:52+05:30 -->

<!-- streak: 2026-11-14T12:38:34+05:30 -->

<!-- streak: 2026-11-14T21:55:03+05:30 -->

<!-- streak: 2026-11-15T10:45:45+05:30 -->

<!-- streak: 2026-11-15T17:02:14+05:30 -->

<!-- streak: 2026-11-15T22:19:43+05:30 -->

<!-- streak: 2026-11-16T11:52:56+05:30 -->

<!-- streak: 2026-11-16T20:09:25+05:30 -->

<!-- streak: 2026-11-17T10:59:07+05:30 -->

<!-- streak: 2026-11-17T15:16:36+05:30 -->

<!-- streak: 2026-11-17T22:33:05+05:30 -->

<!-- streak: 2026-11-18T09:06:18+05:30 -->

<!-- streak: 2026-11-18T16:23:47+05:30 -->

<!-- streak: 2026-11-18T21:40:16+05:30 -->

<!-- streak: 2026-11-19T11:13:29+05:30 -->

<!-- streak: 2026-11-19T20:30:58+05:30 -->

<!-- streak: 2026-11-20T12:20:40+05:30 -->

<!-- streak: 2026-11-20T21:37:09+05:30 -->

<!-- streak: 2026-11-21T10:27:51+05:30 -->

<!-- streak: 2026-11-21T15:44:20+05:30 -->

<!-- streak: 2026-11-21T22:01:49+05:30 -->

<!-- streak: 2026-11-22T11:34:02+05:30 -->

<!-- streak: 2026-11-22T20:51:31+05:30 -->

<!-- streak: 2026-11-23T10:41:13+05:30 -->

<!-- streak: 2026-11-23T17:58:42+05:30 -->

<!-- streak: 2026-11-23T22:15:11+05:30 -->

<!-- streak: 2026-11-24T10:48:24+05:30 -->

<!-- streak: 2026-11-24T19:05:53+05:30 -->

<!-- streak: 2026-11-25T11:55:35+05:30 -->

<!-- streak: 2026-11-25T20:12:04+05:30 -->

<!-- streak: 2026-11-26T09:02:46+05:30 -->

<!-- streak: 2026-11-26T16:19:15+05:30 -->

<!-- streak: 2026-11-26T21:36:44+05:30 -->

<!-- streak: 2026-11-27T10:09:57+05:30 -->

<!-- streak: 2026-11-27T17:26:26+05:30 -->

<!-- streak: 2026-11-27T22:43:55+05:30 -->

<!-- streak: 2026-11-28T11:16:08+05:30 -->

<!-- streak: 2026-11-28T20:33:37+05:30 -->

<!-- streak: 2026-11-29T10:23:19+05:30 -->

<!-- streak: 2026-11-29T15:40:48+05:30 -->

<!-- streak: 2026-11-29T22:57:17+05:30 -->

<!-- streak: 2026-11-30T10:30:30+05:30 -->

<!-- streak: 2026-11-30T19:47:59+05:30 -->

<!-- streak: 2026-12-12 -->
<!-- streak: 2026-12-13 -->

<!-- streak: 2026-12-13T23:59:19 -->

<!-- streak: 2026-12-15T22:19:27 -->

<!-- streak: 2026-12-15T22:20:02 -->

<!-- streak: 2026-12-16T09:15:16 -->

<!-- streak: 2026-12-17T09:00:00 -->

<!-- streak: 2026-12-18T09:06:15 -->

<!-- streak: 2026-12-19T09:03:46 -->

<!-- streak: 2026-12-19T23:48:53 -->

<!-- streak: 2026-12-21T09:13:41 -->

<!-- streak: 2026-12-22T09:09:37 -->

<!-- streak: 2026-12-25T09:09:23 -->

<!-- streak: 2026-12-27T09:43:36 -->
