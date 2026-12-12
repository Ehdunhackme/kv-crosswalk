"""Create blind routing inputs and independently score the live conditional outputs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from direct.coverage_report import read_rows
from direct.id_guard import check_identifier


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prompts", "release", "audit"))
    p.add_argument("--evidence", type=Path, default=Path("evidence/contrast"))
    p.add_argument("--run", type=Path, default=Path("results/contrast-live"))
    args = p.parse_args()
    measured = [
        r for r in read_rows(args.evidence / "forward.jsonl") if r["domain"] == "identifier"
    ]
    if args.mode == "prompts":
        args.run.mkdir(parents=True, exist_ok=True)
        inputs = [{k: r[k] for k in ("case", "document", "question")} for r in measured]
        (args.run / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inputs))
        return
    output = args.evidence / "live-routes.jsonl"
    if args.mode == "release":
        live = read_rows(args.run / "rows")
        if len(live) != len(measured):
            raise ValueError("Incomplete live results")
        output.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in live))
    observed = {r["case"]: r for r in read_rows(output)}
    assert len(observed) == len(measured) == 288
    sums = {}
    for row in measured:
        actual = observed[row["case"]]
        assert actual["raw"] == row["tuned"]["text"]
        retry = check_identifier(row["document"], actual["raw"])[0] != "present"
        assert retry == (actual["native_prefix_tokens"] > 0)
        assert actual["text"] == (row["native"]["text"] if retry else row["tuned"]["text"])
        counts = sums.setdefault(row["task"], Counter())
        counts["n"] += 1
        counts["correct"] += actual["text"].strip() == row["answer"]
        counts["retried"] += retry
    path = args.evidence / "live-summary.json"
    if args.mode == "release":
        path.write_text(json.dumps(sums, indent=2) + "\n")
    else:
        assert json.loads(path.read_text()) == sums
    print(json.dumps(sums))


if __name__ == "__main__":
    main()
