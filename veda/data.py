"""EDGAR: EAGLE disk rows -> VEDA row schema.

Converters keep provenance so mixtures are auditable.
"""
from __future__ import annotations

import json
from pathlib import Path

from .validate import assert_row_schema, ValidationError


def load_ours(shard: Path):
    """GEM shards: state dict + typed questions + soft labels."""
    rows = []
    with open(shard) as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                # Validate loaded row
                try:
                    assert_row_schema(row, row.get("id", "?"))
                    rows.append(row)
                except ValidationError as e:
                    print(f"  SKIP invalid row in {shard.name}: {e}")
    return rows


def ours_to_targets(item: dict) -> list[dict]:
    """Per-question target distributions in option order."""
    if "questions" not in item or "labels" not in item:
        raise ValidationError(f"missing questions/labels keys: {list(item.keys())}")
    out = []
    qmap = {q["key"]: q for q in item["questions"]}
    for key, lab in item["labels"].items():
        if key not in qmap:
            raise ValidationError(f"label key '{key}' not in questions")
        q = qmap[key]
        if q["type"] == "choice":
            keys = list(q["criteria"].keys())
            out.append({"key": key, "kind": "choice",
                        "target": [lab["distribution"][k] for k in keys]})
        elif q["type"] == "score":
            out.append({"key": key, "kind": "score",
                        "target": list(lab["distribution"])})
        else:
            out.append({"key": key, "kind": "noul",
                        "target": [1.0 - lab["p_true"], lab["p_true"]]})
    return out


def nanojev_to_rows(path: Path, arm: str):
    """NanoJev unified rows -> choice rows with Jev teacher soft targets.

    Row: {state: str, questions: {key: {criteria, instructions}},
          teacher: {native_probs: {key: {opt: p}}}}.
    Teacher priority: native_probs (Jev API) -> metadata.behavior_probs
    (expert policy) -> one-hot gold. All renormalized (rounding safety).
    """
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            questions, tgts, kinds = [], [], []
            native = (o.get("teacher") or {}).get("native_probs", {})
            behav = (o.get("metadata") or {}).get("behavior_probs", {})
            gold = o.get("gold", {})
            for key, q in (o.get("questions") or {}).items():
                crit = dict(q.get("criteria", {}))
                if not crit:
                    continue
                tgt = [float(native.get(key, {}).get(k, 0.0)) for k in crit]
                if sum(tgt) <= 0:
                    if isinstance(behav, dict) and any(k in behav for k in crit):
                        tgt = [float(behav.get(k, 0.0)) for k in crit]
                    elif isinstance(gold, dict) and gold.get(key) in crit:
                        tgt = [1.0 if k == gold[key] else 0.0 for k in crit]
                    else:
                        continue  # no signal; skip rather than invent
                s = sum(tgt)
                tgt = [v / s for v in tgt]
                questions.append({"key": key, "type": "choice",
                                  "instructions": str(q.get("instructions", "")),
                                  "criteria": crit})
                tgts.append(tgt)
                kinds.append("choice")
            if not questions:
                continue
            row = {"state": o["state"] if isinstance(o["state"], str)
                   else json.dumps(o["state"]),
                   "questions": questions, "targets": tgts, "kinds": kinds,
                   "provenance": f"nanojev-{arm}-{o.get('id', i)}"}
            try:
                assert_row_schema({"state": row["state"],
                                   "questions": row["questions"],
                                   "targets": row["targets"],
                                   "kinds": row["kinds"]},
                                  row["provenance"])
                rows.append(row)
            except ValidationError as e:
                print(f"  SKIP invalid NanoJev row {row['provenance']}: {e}")
    print(f"  nanojev-{arm}: {len(rows)} rows from {path.name}")
    return rows


def pairwise_to_rows(pairs: list[dict], seed: int = 0):
    """Pairwise (preferred, other) items -> 2-option choice rows.

    Order randomized here AND covered by the global mixture shuffle;
    gold tracked through the permutation. Unused by v12 (no pairwise
    train source on disk yet) — implemented + tested for Stage 2.
    """
    import random
    rng = random.Random(seed)
    rows = []
    for i, p in enumerate(pairs):
        opts = [str(p["preferred"])[:1500], str(p["other"])[:1500]]
        order = [0, 1]
        rng.shuffle(order)
        rows.append({"state": str(p.get("state", ""))[:1500],
                     "questions": [{"key": "pick", "type": "choice",
                                    "instructions": str(p.get("instructions",
                                                              "Which response is better?")),
                                    "criteria": {"A": opts[order[0]],
                                                 "B": opts[order[1]]}}],
                     "targets": [[1.0 if order[j] == 0 else 0.0 for j in (0, 1)]],
                     "kinds": ["choice"],
                     "provenance": f"pair-{p.get('id', i)}"})
    return rows


def titan_to_rows(titan_path: Path, limit: int | None = None):
    """TITAN rows (query/tools/answers) -> choice rows with hard targets."""
    with open(titan_path) as f:
        data = json.loads(f.read()) if titan_path.suffix == ".json" \
            else [json.loads(l) for l in f]
    rows = []
    for ex in data[:limit]:
        tools = json.loads(ex["tools"]) if isinstance(ex["tools"], str) else ex["tools"]
        answers = json.loads(ex["answers"]) if isinstance(ex["answers"], str) else ex["answers"]
        picked = {a["name"] for a in answers}
        criteria = {t["name"]: t.get("description", "") for t in tools}
        target = [1.0 if k in picked else 0.0 for k in criteria]
        s = sum(target) or 1.0
        row = {"id": f"titan_{ex['id']}", "category": "tool_routing",
               "benchmark_map": "BFCL-adjacent",
               "state": {"query": ex["query"]},
               "questions": [{"key": "tool", "type": "choice",
                              "instructions": "Which tool answers the query?",
                              "criteria": criteria}],
               "labels": {"tool": {"distribution": {
                   k: v / s for k, v in zip(criteria, target)}}},
               "provenance": "titan-hard"}
        # Validate each row
        try:
            assert_row_schema({"state": row["state"], "questions": row["questions"],
                              "targets": [[1.0]], "kinds": ["choice"]}, row["id"])
            rows.append(row)
        except ValidationError as e:
            print(f"  SKIP invalid TITAN row {row['id']}: {e}")
    return rows
