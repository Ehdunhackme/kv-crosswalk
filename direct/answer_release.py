"""Package the two answer-fit directions and check them against the released predictions."""

import argparse
import json
from pathlib import Path

from direct.answer_report import summarize
from direct.coverage_report import read_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("evidence/answer-fit"))
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summaries, prompts = {}, {}
    for direction in ("forward", "reverse"):
        run = args.runs / f"answer-fit-{direction}"
        path = args.out / (direction + ".jsonl")
        if not args.audit_only:
            rows = read_rows(run / "rows")
            path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
            (args.out / (direction + "-config.json")).write_bytes(
                (run / "config.json").read_bytes()
            )
        summaries[direction] = summarize(path)
        old = {
            row["case"]: row
            for row in read_rows(args.out.parent / "lexical" / ("coverage-" + direction + ".jsonl"))
            if row["domain"] == "squad"
        }
        current = read_rows(path)
        repeated = {row["case"]: row for row in current if row["task"] == "qa"}
        if old.keys() != repeated.keys():
            raise ValueError("Repeated QA cases differ")
        for key, row in repeated.items():
            if (row["native"]["text"], row["shipped"]["text"]) != (
                old[key]["native"]["text"],
                old[key]["previous"]["text"],
            ):
                raise ValueError("Frozen QA control disagrees")
        prompts[direction] = {
            r["case"]: (r["document"], r["question"], r.get("answer", r.get("refs")))
            for r in current
        }
        config = json.loads((args.out / (direction + "-config.json")).read_text())
        if config["rank"] != 16 or config["training_examples"] != 384:
            raise ValueError("Unexpected training configuration")
    if prompts["forward"] != prompts["reverse"]:
        raise ValueError("Directions used different prompts")
    snapshot = args.out / "summary.json"
    if args.audit_only:
        if json.loads(snapshot.read_text()) != summaries:
            raise ValueError("Released answer-fit numbers changed")
        print("Verified 400 cases, matched prompts and frozen QA controls.")
    else:
        snapshot.write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
