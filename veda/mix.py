"""Mixture builder: EAGLE + GEM + TITAN -> train.jsonl / cal.jsonl.

Row format for train_kaggle.py:
  {state: str|dict, questions: [{key,type,instructions,criteria}],
   targets: [[...] per question], kinds: [...], provenance: str}
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .validate import assert_mixture_quality, assert_row_schema, ValidationError


def shuffle_row_options(row: dict, rng: random.Random) -> dict:
    """Randomize option order, permuting targets identically.

    Kills position bias at the source: v11's mixture had 55.3% of golds at
    position 0 because option order was never shuffled. Seed for repro.
    """
    for q, tgt in zip(row["questions"], row["targets"]):
        crit = q.get("criteria")
        if crit is None:
            continue  # noul without explicit criteria; pack defaults to [no, yes]
        if isinstance(crit, dict):
            keys = list(crit.keys())
            order = list(range(len(keys)))
            rng.shuffle(order)
            q["criteria"] = {keys[i]: crit[keys[i]] for i in order}
            tgt[:] = [tgt[i] for i in order]
        else:
            order = list(range(len(crit)))
            rng.shuffle(order)
            q["criteria"] = [crit[i] for i in order]
            tgt[:] = [tgt[i] for i in order]
    return row


def _row_key(state, questions) -> str:
    """Dedupe key: state hash + question instructions.

    Same state with DIFFERENT questions is legitimate (multi-question
    rows) — only exact (state, question) duplicates are dropped.
    """
    import hashlib
    s = state if isinstance(state, str) else json.dumps(state, sort_keys=True)
    qs = "|".join(sorted(str(q.get("instructions", "")) for q in questions))
    return hashlib.sha256((s + "\x00" + qs).encode()).hexdigest()[:16]


def eagle_rows(ds_path: Path, n: int | None = None, seed: int = 0):
    """EAGLE disk rows -> our rows. Stratify by family if present."""
    from datasets import load_from_disk
    ds = load_from_disk(str(ds_path))
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    if n is not None:
        idx = idx[:n * 3]  # oversample pool, stratify below
    by_kind: dict[str, list] = {}
    for i in idx:
        r = ds[i]
        by_kind.setdefault(str(r.get("kind", "?")), []).append(r)
    pools = list(by_kind.values())
    out = []
    target = n if n is not None else len(idx)
    while len(out) < target and any(pools):
        for p in pools:
            if p and len(out) < target:
                out.append(conv_eagle(p.pop()))
    return out


def conv_eagle(r: dict) -> dict:
    opts = list(r.get("options", []))
    tgt = [float(x) for x in r.get("target", [])]
    kind = str(r.get("kind", "choice"))
    state = r.get("state_json", "")
    return {"state": state if isinstance(state, str) else json.dumps(state),
            "questions": [{"key": "q", "type": kind,
                           "instructions": str(r.get("question", "")),
                           "criteria": {f"opt{i}": str(o) for i, o in enumerate(opts)}
                           if kind == "choice" else [str(o) for o in opts]}],
            "targets": [tgt], "kinds": [kind], "provenance": "eagle-cc0"}


def gem_rows(shards_dir: Path):
    out = []
    for f in sorted(shards_dir.glob("*.jsonl")):
        if "hardneg" in f.name:
            continue
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                state = o["state"]
                # Stringify dict state for consistency
                if isinstance(state, dict):
                    state = json.dumps(state, sort_keys=True)
                tgts, kinds = [], []
                for q in o["questions"]:
                    if q["key"] not in o["labels"]:
                        continue
                    lab = o["labels"][q["key"]]
                    if q["type"] == "choice":
                        keys = list(q["criteria"].keys())
                        tgts.append([lab["distribution"][k] for k in keys])
                    elif q["type"] == "score":
                        tgts.append(list(lab["distribution"]))
                    else:
                        tgts.append([1.0 - lab["p_true"], lab["p_true"]])
                    kinds.append(q["type"])
                if tgts:
                    row = {"state": state,
                           "questions": [q for q in o["questions"] if q["key"] in o["labels"]],
                           "targets": tgts, "kinds": kinds,
                           "provenance": "gem-" + o["id"]}
                    try:
                        assert_row_schema(row, o["id"])
                        out.append(row)
                    except ValidationError as e:
                        print(f"  SKIP invalid GEM row {o['id']}: {e}")
    return out


def build(data_root: Path, out_dir: Path, n_eagle: int | None = None,
          n_titan: int | None = None, seed: int = 0,
          nanojev: bool = False):
    from datasets import load_from_disk
    from .data import titan_to_rows, nanojev_to_rows
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = eagle_rows(data_root / "external" / "eagle" / "train", n_eagle, seed)
    tr = titan_to_rows(data_root / "external" / "titan.json")
    random.Random(seed).shuffle(tr)
    if n_titan is not None:
        tr = tr[:n_titan]
    for r in tr:
        q = r["questions"][0]
        keys = list(q["criteria"].keys())
        rows.append({"state": json.dumps(r["state"]), "questions": r["questions"],
                     "targets": [[r["labels"]["tool"]["distribution"][k]
                                  for k in keys]],
                     "kinds": ["choice"], "provenance": "titan-hard"})
    rows += gem_rows(data_root / "shards")
    if nanojev:
        for arm in ["hard", "soft"]:
            fp = data_root / "external" / "nanojev-data" / "unified" / arm / "train.jsonl"
            if fp.exists():
                rows += nanojev_to_rows(fp, arm)
            else:
                print(f"  SKIP missing NanoJev arm: {fp}")
    random.Random(seed).shuffle(rows)

    # Position-bias fix: shuffle every row's option order (targets permuted
    # identically). v11's mixture had 55.3% of golds at position 0.
    srng = random.Random(seed + 1)
    for r in rows:
        shuffle_row_options(r, srng)
    print(f"  shuffled options in {len(rows)} rows (seed={seed + 1})")

    # Leakage guard: drop train rows with duplicate (state, question), report rate
    seen, deduped, dups = set(), [], 0
    for r in rows:
        h = _row_key(r["state"], r["questions"])
        if h in seen:
            dups += 1
            continue
        seen.add(h)
        deduped.append(r)
    rows = deduped
    print(f"  train dedupe: dropped {dups} exact-duplicate rows, kept {len(rows)}")

    # Validate entire mixture
    stats = assert_mixture_quality(rows, "train")
    print(f"  VALIDATED: {stats}")

    with open(out_dir / "train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"mixture: {len(rows)} rows -> {out_dir / 'train.jsonl'}")

    cal_ds = load_from_disk(str(data_root / "external" / "eagle" / "calibration"))
    cal_rows = []
    leaked = 0
    for i, r in enumerate(cal_ds):
        c = conv_eagle(dict(r))
        if _row_key(c["state"], c["questions"]) in seen:
            leaked += 1
            continue  # leakage: exact (state, question) already in train
        cal_row = {"state": c["state"], "questions": c["questions"],
                   "targets": c["targets"], "kinds": c["kinds"],
                   "provenance": f"eagle-cal-{i}"}  # unique ID per row
        try:
            assert_row_schema(cal_row, f"cal-{i}")
            cal_rows.append(cal_row)
        except ValidationError as e:
            print(f"  SKIP invalid cal row {i}: {e}")
    print(f"  cal leakage filter: dropped {leaked} overlapping rows, kept {len(cal_rows)}")

    cal_stats = assert_mixture_quality(cal_rows, "calibration", check_dominance=False)
    print(f"  VALIDATED cal: {cal_stats}")

    with open(out_dir / "cal.jsonl", "w") as f:
        for r in cal_rows:
            f.write(json.dumps(r) + "\n")
    print(f"calibration: {len(cal_rows)} rows -> {out_dir / 'cal.jsonl'}")
