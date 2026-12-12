"""Audit and summarize the paired calibration-coverage experiment without a GPU."""

import argparse
import json
from pathlib import Path
import re
from statistics import mean

from direct.data import qa_score
from direct.report import paired

ID = re.compile(r"[A-Z]{3}-[A-Z]{3}-[0-9]{2}")


def read_rows(path):
    if path.is_dir():
        return [json.loads(p.read_text()) for p in sorted(path.glob("*.json"))]
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def summarize(path, ids_only=False):
    rows = read_rows(path)
    ids = [r for r in rows if r["domain"] == "identifier"]
    qa = [r for r in rows if r["domain"] == "squad"]
    expected = {(p, g, v) for p in range(16) for g in ("aligned", "mismatched") for v in range(2)}
    if len(ids) != 64 or {(r["pair"], r["group"], r["version"]) for r in ids} != expected:
        raise ValueError("Incomplete identifier cohort")
    if len(qa) != (0 if ids_only else 20) or len({r["article"] for r in qa}) != len(qa):
        raise ValueError("Incomplete QA cohort")
    result = {}
    lexical = "causal" in ids[0]
    arms = (
        ("native", "shipped", "baseline", "causal", "cover")
        if lexical
        else ("native", "previous", "expanded")
    )
    for arm in arms:
        for r in ids:
            output = r[arm]["text"]
            first = ID.search(output)
            if (r[arm]["strict"], r[arm]["first"]) != (
                output.strip() == r["answer"],
                bool(first and first.group() == r["answer"]),
            ):
                raise ValueError("ID score mismatch")
        for r in qa:
            scores = qa_score(r[arm]["text"], r["refs"])
            if any(r[arm][k] != v for k, v in scores.items()):
                raise ValueError("QA score mismatch")
        swaps = {(r["pair"], r["group"]) for r in ids if not r[arm]["strict"]}
        result[arm] = dict(
            strict=sum(r[arm]["strict"] for r in ids),
            first=sum(r[arm]["first"] for r in ids),
            both_versions=32 - len(swaps),
            aligned=sum(r[arm]["strict"] for r in ids if r["group"] == "aligned"),
            mismatched=sum(r[arm]["strict"] for r in ids if r["group"] == "mismatched"),
            qa_em=sum(r[arm]["em"] for r in qa),
            qa_f1=100 * mean(r[arm]["f1"] for r in qa) if qa else None,
        )
    comparisons = (
        (
            ("causal", "baseline"),
            ("cover", "baseline"),
            ("cover", "causal"),
            ("causal", "shipped"),
            ("cover", "shipped"),
        )
        if lexical
        else (("expanded", "previous"),)
    )
    for a, b in comparisons:
        result[a + "_vs_" + b] = {
            "strict": paired(ids, "strict", "pair", a, b),
            "qa_f1": paired(qa, "f1", "article", a, b) if qa else None,
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rows", type=Path, help="Case directory or release JSONL file")
    p.add_argument("--ids-only", action="store_true")
    args = p.parse_args()
    print(json.dumps(summarize(args.rows, args.ids_only), indent=2))
