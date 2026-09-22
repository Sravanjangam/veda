"""Loaders: our JSONL shards + xLAM-60k + OpenJev disk -> one row format.

Row: {text_inputs built by pack.pack_row, targets: per-question distributions,
kind tags}. Converters keep provenance so mixtures are auditable.
"""
from __future__ import annotations

import json
from pathlib import Path


def load_ours(shard: Path):
    """Our shards: state dict + typed questions + soft labels."""
    rows = []
    for line in open(shard):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def ours_to_targets(item: dict) -> list[dict]:
    """Per-question target distributions in option order."""
    out = []
    qmap = {q["key"]: q for q in item["questions"]}
    for key, lab in item["labels"].items():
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


def xlam_to_rows(xlam_path: Path, limit: int | None = None):
    """xLAM-60k (query/tools/answers) -> choice rows with hard targets.

    Tools become options (name + description as criteria text); the answered
    tool gets mass 1.0. Downstream relabel softens these with teachers.
    """
    data = json.loads(open(xlam_path).read()) if xlam_path.suffix == ".json" \
        else [json.loads(l) for l in open(xlam_path)]
    rows = []
    for ex in data[:limit]:
        tools = json.loads(ex["tools"]) if isinstance(ex["tools"], str) else ex["tools"]
        answers = json.loads(ex["answers"]) if isinstance(ex["answers"], str) else ex["answers"]
        picked = {a["name"] for a in answers}
        criteria = {t["name"]: t.get("description", "") for t in tools}
        target = [1.0 if k in picked else 0.0 for k in criteria]
        s = sum(target) or 1.0
        rows.append({"id": f"xlam_{ex['id']}", "category": "tool_routing",
                     "benchmark_map": "BFCL-adjacent",
                     "state": {"query": ex["query"]},
                     "questions": [{"key": "tool", "type": "choice",
                                    "instructions": "Which tool answers the query?",
                                    "criteria": criteria}],
                     "labels": {"tool": {"distribution": {
                         k: v / s for k, v in zip(criteria, target)}}},
                     "provenance": "xlam-60k-hard"})
    return rows
