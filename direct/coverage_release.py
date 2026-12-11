"""Package the coverage and lexical experiments and regenerate their matched comparisons."""

import argparse
import json
from pathlib import Path

from direct.coverage_report import read_rows, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("evidence/lexical"))
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    configs = {}
    for study in ("coverage", "lexical", "lexical-rep"):
        summary[study] = {}
        by_direction = {}
        for direction in ("forward", "reverse"):
            name = f"{study}-{direction}"
            path = args.out / (name + ".jsonl")
            if not args.audit_only:
                data = read_rows(args.runs / name / "rows")
                path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in data))
                configs[name] = json.loads((args.runs / name / "config.json").read_text())
            summary[study][direction] = summarize(path, ids_only=study == "lexical-rep")
            by_direction[direction] = {
                r["case"]: (r["document"], r["question"], tuple(r["refs"])) for r in read_rows(path)
            }
        if by_direction["forward"] != by_direction["reverse"]:
            raise ValueError("Directions used different test prompts")
    for direction in ("forward", "reverse"):
        first = read_rows(args.out / f"coverage-{direction}.jsonl")
        second = read_rows(args.out / f"lexical-{direction}.jsonl")
        a = {r["case"]: r for r in first if r["domain"] == "squad"}
        b = {r["case"]: r for r in second if r["domain"] == "squad"}
        if set(a) != set(b):
            raise ValueError("Different QA cohort")
        for k, old in a.items():
            for left, right in (
                ("previous", "shipped"),
                ("expanded", "baseline"),
                ("native", "native"),
            ):
                if old[left]["text"] != b[k][right]["text"]:
                    raise ValueError("Frozen QA control changed")
    snapshot = args.out / "summary.json"
    if args.audit_only:
        if json.loads(snapshot.read_text()) != summary:
            raise ValueError("Stored summary differs from audited cases")
        print("Verified six completed cohorts and repeated QA controls.")
    else:
        snapshot.write_text(json.dumps(summary, indent=2) + "\n")
        (args.out / "configs.json").write_text(json.dumps(configs, indent=2) + "\n")


if __name__ == "__main__":
    main()
