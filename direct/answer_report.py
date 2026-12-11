"""Audit free-generation results, preserving each task and each matched layout."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from direct.coverage_report import ID, read_rows
from direct.data import qa_score
from direct.report import paired


def summarize(path):
    groups = defaultdict(list)
    all_rows = read_rows(path)
    if len({r["case"] for r in all_rows}) != len(all_rows):
        raise ValueError("Duplicate cases")
    for row in all_rows:
        groups[row["task"]].append(row)
    expected = {"test": 64, "replication": 64, "other_depot": 32, "qa": 20, "qa_new": 20}
    if {k: len(v) for k, v in groups.items()} != expected:
        raise ValueError("Incomplete cohorts")
    result = {}
    used = set()
    for task in expected:
        rows = groups[task]
        ids = rows[0]["domain"] == "identifier"
        if ids:
            vals = {v for r in rows for v in ID.findall(r["document"])}
            if vals & used:
                raise ValueError("Overlap across ID tests")
            used.update(vals)
            if {(r["pair"], r["group"], r["version"]) for r in rows} != {
                (p, g, v)
                for p in range(len(rows) // 4)
                for g in ("aligned", "mismatched")
                for v in range(2)
            }:
                raise ValueError("Missing ID layout")
        elif len({r["article"] for r in rows}) != 20:
            raise ValueError("Duplicate QA article")
        arms = {}
        for arm in ("native", "shipped", "tuned"):
            if ids:
                for r in rows:
                    text = r[arm]["text"]
                    hit = ID.search(text)
                    if (r[arm]["strict"], r[arm]["first"]) != (
                        text.strip() == r["answer"],
                        bool(hit and hit.group() == r["answer"]),
                    ):
                        raise ValueError("ID score mismatch")
                missed = {(r["pair"], r["group"]) for r in rows if not r[arm]["strict"]}
                arms[arm] = {
                    "exact": sum(r[arm]["strict"] for r in rows),
                    "n": len(rows),
                    "both_versions": len(rows) // 2 - len(missed),
                    "first_id": sum(r[arm]["first"] for r in rows),
                    "aligned": sum(r[arm]["strict"] for r in rows if r["group"] == "aligned"),
                    "mismatched": sum(r[arm]["strict"] for r in rows if r["group"] == "mismatched"),
                }
            else:
                for r in rows:
                    s = qa_score(r[arm]["text"], r["refs"])
                    if any(r[arm][k] != v for k, v in s.items()):
                        raise ValueError("QA scoring error")
                arms[arm] = {
                    "exact": sum(r[arm]["em"] for r in rows),
                    "n": len(rows),
                    "f1": 100 * mean(r[arm]["f1"] for r in rows),
                }
        arms["paired_change"] = paired(
            rows, "strict" if ids else "f1", "pair" if ids else "article", "tuned", "shipped"
        )
        result[task] = arms
    if {r["document"] for r in groups["qa"]} & {r["document"] for r in groups["qa_new"]}:
        raise ValueError("Repeated QA paragraph")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path)
    print(json.dumps(summarize(p.parse_args().cases), indent=2))
