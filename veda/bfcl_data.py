"""BFCL -> selection-only rows (function-name picking, args ignored).

Setup mirrors Jev's MetaTool eval: k=5 distractors + gold.
Irrelevance split: gold = 'none of these' (abstention probe).
"""
from __future__ import annotations

import json
import random
from pathlib import Path


def load_funcs(path: Path):
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def bfcl_to_rows(files: list[Path], k: int = 5, seed: int = 0,
                 include_irrelevance: bool = True):
    """Single-gold rows only (simple + irrelevance).

    multiple/parallel/multi-turn items need multi-gold top-k scoring —
    out of scope for this kernel, documented, not silently forced.
    """
    rng = random.Random(seed)
    # Pool all functions for distractor sampling
    pool = {}  # name -> description
    per_file = {}
    for fp in files:
        items = load_funcs(fp)
        per_file[fp.name] = items
        for it in items:
            for fn in it.get("function", []):
                pool.setdefault(fn["name"], fn.get("description", ""))
    rows = []
    for fname, items in per_file.items():
        is_irr = "irrelevance" in fname
        is_multi = any(s in fname for s in
                       ["multiple", "parallel", "multi_turn", "chatable",
                        "miss_func", "miss_param", "long_context"])
        for it in items:
            presented = list(it.get("function", []))
            qtext = it.get("question", [[]])[0]
            qtext = " ".join(
                m.get("content", "") for m in qtext
                if isinstance(m, dict))[:1200]
            if is_irr:
                if not include_irrelevance:
                    continue
                # gold = none; presented + sampled distractors + none
                shown = [f["name"] for f in presented]
                extra = [n for n in pool if n not in shown]
                rng.shuffle(extra)
                opts = (shown + extra)[:k] + ["none of these"]
                gold = "none of these"
            elif is_multi:
                continue  # multi-gold items need top-k scoring; documented skip
            else:
                # single: the item's function is the gold; sample k-1 distractors
                gold_names = [f["name"] for f in presented]
                if not gold_names:
                    continue
                gold = gold_names[0]
                distract = [n for n in pool if n not in gold_names]
                rng.shuffle(distract)
                opts = gold_names[:1] + distract[:k - 1]
                rng.shuffle(opts)
            rows.append({
                "state": qtext,
                "instructions": "Which function answers the query? Pick none of these if none fits.",
                "criteria": {o: pool.get(o, "") for o in opts},
                "gold": gold, "kind": "choice",
                "provenance": f"bfcl-{fname}-{it.get('id', '?')}"})
    return rows
