# Changelog

All notable changes to VEDA are recorded here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- `pyproject.toml`: corrected the PEP 517 build backend from the non-existent
  `setuptools.backends._legacy:_Backend` to `setuptools.build_meta`. The
  `pip install -e .` quickstart command previously failed on import.
- `README.md`: corrected the smoke-test command from `python -m veda.tests.test_smoke`
  to `pytest tests/test_smoke.py`. No `veda/tests/` package exists; the test
  module lives at `tests/test_smoke.py`.

### Changed
- Removed 10 committed `.pyc` files from `veda/__pycache__/` and added
  `.gitignore` so compiled bytecode is no longer tracked.
- Model weights, checkpoints, logs, and PID files are now ignored. `checkpoints/`
  and `release/veda-v11.pt` exceed GitHub's 100MB per-file blob limit and cannot
  be pushed.

### Added
- `LICENSE` — MIT, matching `license = {text = "MIT"}` already declared in
  `pyproject.toml`.
- `requirements.txt` — pinned runtime and dev dependencies for reproducible
  Kaggle kernel builds.
- `CONTRIBUTING.md` — dev workflow, commit conventions, and the rule that raw
  numbers are reported before fitted ones.
- `.gitignore`

## [0.1.0]

Initial internal release. ModernBERT-base (149M) backbone, parallel
shared-encoder decision head with learned calibration.

- v11 shipped: internal cal ep0 84.5% / ep1 90.6%, Brier 0.087
- External: JudgeBench 47.4%, RewardBench 52.1%, BFCL-selection 73.4%
- Known defect: position bias (55% gold-at-0 in training data)