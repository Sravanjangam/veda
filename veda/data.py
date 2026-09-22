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
