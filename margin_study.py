"""Compare a target's preference for two nearly identical IDs across cache paths."""

import argparse
import random
from pathlib import Path

import torch

from challenge import inspect_id, make_one_letter_cases
from common import (
    check_run_config,
    gpu_idle_for_us,
    load_translator,
    log_scores,
    score,
    score_questions,
    translator_config,
    write_json,
)
from corpus import QUESTION, code

CONDITIONS = ("short", "archive")
BLIND = "Dispatch manifest. Depot assignments are unavailable."


def add_archive(row, seed):
    rng = random.Random(f"{seed}-{row['pair']}-archive")
    header, *depots = row["document"].splitlines()
    records = [header]
    for index, depot in enumerate(depots):
        for slot in range(8):
            value = code(rng)
            if value in row["document"]:
                raise ValueError("An archive ID collides with a current assignment")
            records.append(
                f"Archive {index * 8 + slot + 1:02d}. Bay {index + 1}-{slot + 1}. Confirmation ID: {value}."
            )
        records.append(depot)
    return "\n".join(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = args.out / "rows"
    rows.mkdir(exist_ok=True)
    gpu_idle_for_us()
    torch.manual_seed(args.seed)
    config = translator_config(
        args.seed,
        QUESTION,
        protocol=1,
        layouts=args.pairs,
        conditions=CONDITIONS,
        blind_document=BLIND,
    )
    check_run_config(args.out, config)
    enc = load_translator()
    tokenizers = (enc.source_tokenizer, enc.target_tokenizer)
    cases = make_one_letter_cases(*tokenizers, args.pairs, args.seed)
    question = enc.question(
        QUESTION, metric="free", max_tokens=24, sampling={"temperature": 0.0, "seed": args.seed}
    )
    blind = enc.encode(BLIND, questions=[question]).full
    blind_table = {}
    for case in cases:
        candidates = (case["answer"], case["decoy"])
        scoring, lengths = score_questions(enc.target_tokenizer, question, candidates)
        if candidates not in blind_table:
            gpu_idle_for_us()
            null = enc.answer_hf(blind, scoring, native=True)
            blind_scores = log_scores(null, lengths)
            blind_table[candidates] = blind_scores
            blind_table[candidates[::-1]] = dict(
                correct_logp=blind_scores["decoy_logp"],
                decoy_logp=blind_scores["correct_logp"],
                margin=-blind_scores["margin"],
            )
        for condition in CONDITIONS:
            path = rows / f"{case['case']}-{condition}.json"
            if path.exists():
                continue
            gpu_idle_for_us()
            doc = case["document"] if condition == "short" else add_archive(case, args.seed)
            boundaries = inspect_id(tokenizers, doc, "North", case["answer"])
            if [sorted(v) for v in boundaries] != [
                case["source_boundaries"],
                case["target_boundaries"],
            ]:
                raise ValueError("Archive changed the ID boundary condition")
            counts = [len(t.encode(doc, add_special_tokens=False)) for t in tokenizers]
            if counts[0] > enc.config["max_doc_tokens"]:
                raise ValueError("Document would be truncated")
            full = enc.encode(doc, questions=[question]).full
            rec = dict(
                case,
                document=doc,
                condition=condition,
                source_tokens=counts[0],
                target_tokens=counts[1],
                candidate_tokens=lengths,
                blind=blind_table[candidates],
            )
            for arm in ("native", "translated"):
                correct, decoy, generated = enc.answer_hf(
                    full, [*scoring, question], native=arm == "native"
                )
                rec[arm] = dict(
                    **log_scores([correct, decoy], lengths),
                    **score(generated["text"], case["answer"]),
                )
            write_json(path, rec)
            print(
                f"{path.stem} {rec['native']['margin']:.2f} {rec['translated']['margin']:.2f}",
                flush=True,
            )
            del full
    if len(list(rows.glob("*.json"))) != 8 * args.pairs:
        raise ValueError("Incorrect number of output rows")
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
