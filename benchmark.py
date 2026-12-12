import argparse
import json
import time
from pathlib import Path

from challenge import make_one_letter_cases
from common import (
    check_run_config,
    gpu_idle_for_us,
    load_translator,
    score,
    translator_config,
    write_json,
)
from corpus import QUESTION, make_cases


def summary(rows, seconds, gpu_mib):
    groups = {}
    for group in ["all", "aligned", "mismatched"]:
        cohort = [row for row in rows if group == "all" or row["group"] == group]
        entries = {}
        for arm in ["native", "translated"]:
            pairs = {}
            for row in cohort:
                pairs.setdefault((row["pair"], row["group"]), []).append(row[arm]["strict"])
            entries[arm] = {
                "strict_correct": sum(r[arm]["strict"] for r in cohort),
                "unique_id_correct": sum(r[arm]["unique_id"] for r in cohort),
                "paired_both_strict": sum(len(p) == 2 and all(p) for p in pairs.values()),
                "complete_pairs": sum(len(p) == 2 for p in pairs.values()),
            }
        groups[group] = {"cases": len(cohort), **entries}
    return {
        "groups": groups,
        "invocation_seconds": round(seconds, 2),
        "peak_allocated_gpu_mib": round(gpu_mib),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pairs",
        type=int,
        required=True,
        help="pairs per boundary group (4 documents per pair count)",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=("pilot", "one-letter"), default="pilot")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("positive --pairs required")
    import torch

    torch.manual_seed(args.seed)
    gpu_idle_for_us()
    args.out.mkdir(parents=True, exist_ok=True)
    config = translator_config(args.seed, QUESTION, pairs_per_group=args.pairs, level=0)
    if args.suite != "pilot":
        config["suite"] = args.suite
    check_run_config(args.out, config)
    log = args.out / "cases.jsonl"
    rows = (
        [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        if log.exists()
        else []
    )
    done = {r["case"] for r in rows}
    if len(done) != len(rows):
        raise RuntimeError("Duplicate case IDs in saved results.")
    start = time.monotonic()
    print("Loading frozen source, target and translator", flush=True)
    enc = load_translator()
    generate = make_one_letter_cases if args.suite == "one-letter" else make_cases
    cases = generate(enc.source_tokenizer, enc.target_tokenizer, args.pairs, args.seed)
    expected = {case["case"] for case in cases}
    if not done <= expected:
        raise ValueError("Saved results contain unknown case IDs")
    if len(expected) != len(cases):
        raise ValueError("Duplicate case IDs in generated data")
    if done == expected:
        print("COMPLETE", json.dumps(summary(rows, 0, 0)["groups"]["all"]), flush=True)
        return
    print(f"Dataset ready: {len(cases)} documents; {len(done)} already saved", flush=True)
    q = enc.question(
        QUESTION, metric="free", max_tokens=24, sampling={"temperature": 0.0, "seed": args.seed}
    )
    with log.open("a", buffering=1) as sink, torch.inference_mode():
        for case in cases:
            if case["case"] in done:
                continue
            gpu_idle_for_us()
            doc = enc.encode(case["document"], questions=[q])
            rec = dict(case)
            for arm in ("native", "translated"):
                text = enc.answer_hf(doc.full, [q], native=arm == "native")[0]["text"]
                rec[arm] = score(text, case["answer"])
            sink.write(json.dumps(rec) + "\n")
            rows.append(rec)
            report = summary(
                rows, time.monotonic() - start, torch.cuda.max_memory_allocated() / 2**20
            )
            write_json(args.out / "summary.json", report)
            print(
                f"{len(rows)}/{len(cases)} {case['case']} native={rec['native']['strict']} translated={rec['translated']['strict']}",
                flush=True,
            )
            del doc
    if len(rows) != len(cases):
        raise RuntimeError("Incomplete run")
    print("COMPLETE", json.dumps(report["groups"]["all"]), flush=True)


if __name__ == "__main__":
    main()
