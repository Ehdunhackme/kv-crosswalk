"""Regenerate study tables from the release JSONL files with the Python standard library."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean, median
from direct.data import qa_score

ARMS = ("native", "header", "last", "pool", "window", "learned")


def rows(path):
    result = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len({r["case"] for r in result}) != len(result):
        raise ValueError(f"Duplicate cases in {path}")
    return result


def paired(batch, metric, unit, first="learned", second="window"):
    clusters = defaultdict(list)
    for r in batch:
        clusters[r[unit]].append(float(r[first][metric]) - float(r[second][metric]))
    values = [mean(clusters[k]) for k in sorted(clusters)]
    rng = random.Random(3130)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return {
        "points": 100 * mean(values),
        "low": 100 * draws[124],
        "high": 100 * draws[4874],
        "clusters": len(values),
    }


def analyze(dataset):
    ids = [r for r in dataset if r["domain"] == "identifier"]
    qa = [r for r in dataset if r["domain"] == "squad"]
    expected = {(p, g, v) for p in range(8) for g in ("aligned", "mismatched") for v in (0, 1)}
    if (
        {(r["pair"], r["group"], r["version"]) for r in ids} != expected
        or len(ids) != 32
        or len({r["article"] for r in qa}) != len(qa)
        or len(qa) != 20
    ):
        raise ValueError("Incomplete matched test design")
    by_arm = {}
    for arm in ARMS:
        twins = defaultdict(list)
        for r in ids:
            s = r[arm]
            if s["strict"] != (s["text"].strip() == r["answer"]) or not math.isclose(
                s["margin"], s["correct_logp"] - s["decoy_logp"], abs_tol=1e-6
            ):
                raise ValueError("Inconsistent ID score")
            twins[(r["pair"], r["group"])].append(s["strict"])
        for r in qa:
            s = qa_score(r[arm]["text"], r["refs"])
            if any(not math.isclose(float(s[k]), float(r[arm][k])) for k in s):
                raise ValueError("Inconsistent QA score")
        by_arm[arm] = {
            "id_exact": sum(r[arm]["strict"] for r in ids),
            "paired_correct": sum(all(v) for v in twins.values()),
            "aligned": sum(r[arm]["strict"] for r in ids if r["group"] == "aligned"),
            "mismatched": sum(r[arm]["strict"] for r in ids if r["group"] == "mismatched"),
            "prefers_correct": sum(r[arm]["margin"] > 0 for r in ids),
            "qa_em": sum(r[arm]["em"] for r in qa),
            "qa_f1_pct": 100 * mean(r[arm]["f1"] for r in qa),
        }
        if arm not in ("native", "header"):
            by_arm[arm]["median_mapping_ms"] = median(r[arm]["mapping_ms"] for r in dataset)
    discordance = Counter((r["learned"]["strict"], r["window"]["strict"]) for r in ids)
    return {
        "identifier_n": len(ids),
        "qa_n": len(qa),
        "arms": by_arm,
        "id_learned_minus_window": paired(ids, "strict", "pair"),
        "qa_f1_learned_minus_window": paired(qa, "f1", "article"),
        "learned_only_ids": discordance[True, False],
        "window_only_ids": discordance[False, True],
        "median_source_capture_ms": median(r["source_capture_ms"] for r in dataset),
        "receiver_token_range": [
            min(r["target_rows"] for r in dataset),
            max(r["target_rows"] for r in dataset),
        ],
    }


def summary(root):
    suites = {d: rows(root / (d + ".jsonl")) for d in ("forward", "reverse")}

    def identity(r):
        return (r["case"], r["document"], r["question"], tuple(r["refs"]))

    if {identity(r) for r in suites["forward"]} != {identity(r) for r in suites["reverse"]}:
        raise ValueError("Directions evaluated different prompts")
    result = {d: analyze(s) for d, s in suites.items()}
    result["repairs"] = {}
    for d in suites:
        repaired = rows(root / ("repair-" + d + ".jsonl"))
        if len(repaired) != 16:
            raise ValueError("Incomplete repair set")
        for r in repaired:
            a, b = r["selected_rows"], r["control_rows"]
            if len(a) != len(b) or set(a) & set(b) or not a:
                raise ValueError("Invalid matched-count repair mask")
        arms = ("mapped", "native", "native_keys", "native_values", "two_ids", "control_positions")
        result["repairs"][d] = {
            arm: {
                "exact": sum(r[arm]["text"].strip() == r["answer"] for r in repaired),
                "prefers_correct": sum(r[arm]["margin"] > 0 for r in repaired),
            }
            for arm in arms
        }
    result["recolor"] = {}
    for d in suites:
        rc = rows(root / ("recolor-" + d + ".jsonl"))
        if len(rc) != 32 or len({(r["pair"], r["group"], r["version"]) for r in rc}) != 32:
            raise ValueError("Incomplete recoloring cohort")
        result["recolor"][d] = {
            a: {
                "exact": sum(r[a]["text"].strip() == r["answer"] for r in rc),
                "prefers_correct": sum(r[a]["margin"] > 0 for r in rc),
            }
            for a in ("native", "learned", "keys", "values")
        }
        result["recolor"][d]["keys_minus_learned"] = paired(rc, "strict", "pair", "keys", "learned")
    result["replication"] = {}
    for d in suites:
        checks = rows(root / ("replicate-" + d + ".jsonl"))
        ids = [r for r in checks if r["domain"] == "identifier"]
        qa = [r for r in checks if r["domain"] == "squad"]
        if len(ids) != 64 or len({r["pair"] for r in ids}) != 16 or len(qa) != 20:
            raise ValueError("Incomplete replication")
        old = {r["case"]: r for r in suites[d] if r["domain"] == "squad"}
        if {r["case"] for r in qa} != set(old):
            raise ValueError("Wrong QA cohort")
        result["replication"][d] = {}
        for a in ("native", "learned", "keys"):
            for r in qa:
                if r[a]["em"] != qa_score(r[a]["text"], r["refs"])["em"]:
                    raise ValueError("Replication exact score differs")
            result["replication"][d][a] = {
                "exact": sum(r[a]["text"].strip() == r["answer"] for r in ids),
                "prefers_correct": sum(r[a]["margin"] > 0 for r in ids),
                "qa_f1_pct": 100 * mean(r[a]["f1"] for r in qa),
                "qa_em": sum(r[a]["em"] for r in qa),
            }
        result["replication"][d]["keys_minus_learned"] = paired(
            ids, "strict", "pair", "keys", "learned"
        )
    pilot = rows(root / "exploratory.jsonl")
    if len(pilot) != 32:
        raise ValueError("Incomplete exploratory run")
    result["exploratory"] = {
        a: {
            "exact": sum(r[a]["text"].strip() == r["answer"] for r in pilot),
            "prefers_correct": sum(r[a]["margin"] > 0 for r in pilot),
        }
        for a in ("native", "header", "last", "pool")
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, nargs="?", default=Path("evidence"))
    args = p.parse_args()
    print(json.dumps(summary(args.root), indent=2))
