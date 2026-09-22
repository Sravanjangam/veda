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


def eagle_rows(ds_path: Path, n: int, seed: int = 0):
    """EAGLE disk rows -> our rows. Stratify by family if present."""
    from datasets import load_from_disk
    ds = load_from_disk(str(ds_path))
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    by_kind: dict[str, list] = {}
    for i in idx:
        r = ds[i]
        by_kind.setdefault(str(r.get("kind", "?")), []).append(r)
    pools = list(by_kind.values())
    out = []
    while len(out) < n and any(pools):
        for p in pools:
            if p and len(out) < n:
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


def build(data_root: Path, out_dir: Path, n_eagle: int = 20000,
          n_titan: int = 8000, seed: int = 0):
    from datasets import load_from_disk
    from .data import titan_to_rows
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = eagle_rows(data_root / "external" / "eagle" / "train", n_eagle, seed)
    tr = titan_to_rows(data_root / "external" / "titan.json")
    random.Random(seed).shuffle(tr)
    for r in tr[:n_titan]:
        q = r["questions"][0]
        keys = list(q["criteria"].keys())
        rows.append({"state": json.dumps(r["state"]), "questions": r["questions"],
                     "targets": [[r["labels"]["tool"]["distribution"][k]
                                  for k in keys]],
                     "kinds": ["choice"], "provenance": "titan-hard"})
    rows += gem_rows(data_root / "shards")
    random.Random(seed).shuffle(rows)

    # Validate entire mixture
    stats = assert_mixture_quality(rows, "train")
    print(f"  VALIDATED: {stats}")

    with open(out_dir / "train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"mixture: {len(rows)} rows -> {out_dir / 'train.jsonl'}")

    cal_ds = load_from_disk(str(data_root / "external" / "eagle" / "calibration"))
    cal_rows = []
    for i, r in enumerate(cal_ds):
        c = conv_eagle(dict(r))
        cal_row = {"state": c["state"], "questions": c["questions"],
                   "targets": c["targets"], "kinds": c["kinds"],
                   "provenance": f"eagle-cal-{i}"}  # unique ID per row
        try:
            assert_row_schema(cal_row, f"cal-{i}")
            cal_rows.append(cal_row)
        except ValidationError as e:
            print(f"  SKIP invalid cal row {i}: {e}")

    cal_stats = assert_mixture_quality(cal_rows, "calibration", check_dominance=False)
    print(f"  VALIDATED cal: {cal_stats}")

    with open(out_dir / "cal.jsonl", "w") as f:
        for r in cal_rows:
            f.write(json.dumps(r) + "\n")
    print(f"calibration: {len(cal_rows)} rows -> {out_dir / 'cal.jsonl'}")
