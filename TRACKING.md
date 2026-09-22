# VEDA Tracking — codenames only

## Codename legend

| Codename | Role |
|---|---|
| **LYNX** | Architecture to beat |
| **EAGLE** | Teacher data (79k CC0) + calibration |
| **FALCON** | Teacher distillation (0.6B) |
| **TITAN** | Tool-calling data (60k) |
| **SHADOW** | Desktop grounding data |
| **GEM** | Our 380 internal seeds |
| **PRISM** | Final eval benchmark |
| **TIGER** | Computer-use runtime |

## Sprint status

| Step | Status | Started | Done | Notes |
|---|---|---|---|---|
| Step 0 codename lock | done | 02:50 | 02:50 | All refs renamed |
| Step 1 mixture | done | 02:55 | 03:30 | EAGLE train+cal on disk, TITAN ready, GEM in shards/ |
| Step 2 recipe port | done | 03:10 | 03:25 | ParallelDecisionModel + pack + train + serve, CPU smoke green |
| Step 3 Kaggle train | pending | — | — | train_kaggle.py ready, needs GPU |
| Step 4 PRISM eval | pending | — | — | |
| Step 5 CUA/TIGER integration | pending | — | — | |

## Changelog

- 2026-09-22 02:50 UTC: sprint started, codename lock, data pulled
- 2026-09-22 03:10 UTC: veda core code scaffolded (model, pack, data, train, serve)
- 2026-09-22 03:25 UTC: CPU smoke green (2 parallel decisions, finite loss)
- 2026-09-22 03:30 UTC: all dataset refs renamed to codenames, dirs renamed on disk
