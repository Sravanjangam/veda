# Contributing to VEDA

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Verify the install before doing anything else:

```bash
pytest tests/test_smoke.py
```

## Ground rules

These come from `PLAN.md` and are not negotiable.

- **Report raw numbers first, fitted second.** If a calibration or threshold was
  tuned, say so next to the number.
- **Same-harness eval.** Never compare a score from a different eval script or
  kernel version against one that is. Note the harness version in the commit.
- **Below-parity at epoch 2 means pivot the backbone**, not extend training.
- **Never commit weights.** `checkpoints/` and `*.pt` are gitignored because they
  exceed GitHub's 100MB blob limit. Publish approved checkpoints as GitHub Release assets with SHA-256 checksums.

## Commit messages

Lowercase, imperative, under ~72 chars. Conventional Commit prefixes:

```
train: add v12 warm-start from v11 weights
eval: public suite on kernel E — Banking77 13.5%
data: filter GEM seeds to ~30k valuable rows
fix: mask padding in brier_eval
docs: record position-bias reversal result
```

## Secrets

Never commit API tokens. `monitor.sh` previously hardcoded a Kaggle token on
line 3 — read it from the environment instead:

```bash
export KAGGLE_API_TOKEN=...
```

`.env` files are gitignored. If you ever commit a secret, rotate it
immediately; assume anything pushed is compromised.

## Pull requests

- Base branch is `veda-1.0`. `main` tracks the released milestone state.
- Include the eval output that justifies the claim, not just a summary.
- If numbers changed, update `STATUS.md` and `CHANGELOG.md` in the same commit.