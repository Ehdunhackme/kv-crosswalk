"""Cross two same-layout documents at the public source-row injection boundary."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from challenge import make_one_letter_cases
from common import (
    check_run_config,
    gpu_idle_for_us,
    load_translator,
    log_scores,
    score_questions,
    translator_config,
    write_json,
)
from corpus import QUESTION


def offsets(tokenizer, text):
    return tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]


def classify(text, recipient, donor):
    return {recipient: "recipient", donor: "donor"}.get(text.strip(), "other")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    torch.manual_seed(args.seed)
    gpu_idle_for_us()
    rows = args.out / "rows"
    rows.mkdir(parents=True, exist_ok=True)
    config = translator_config(args.seed, QUESTION, protocol=1, layouts=args.pairs)
    check_run_config(args.out, config)
    enc = load_translator()
    ts = (enc.source_tokenizer, enc.target_tokenizer)
    question = enc.question(
        QUESTION, metric="free", max_tokens=24, sampling={"temperature": 0.0, "seed": args.seed}
    )
    pairs = defaultdict(list)
    for case in make_one_letter_cases(*ts, args.pairs, args.seed):
        pairs[case["pair"], case["group"]].append(case)
    for twins in pairs.values():
        left, right = twins
        if any(offsets(t, left["document"]) != offsets(t, right["document"]) for t in ts):
            continue
        paths = [rows / (r["case"] + ".json") for r in twins]
        if all(p.exists() for p in paths):
            continue
        hidden = []
        for twin in twins:
            gpu_idle_for_us()
            hidden.append(enc.source_rows(twin["document"]))
        for i, (r, path) in enumerate(zip(twins, paths, strict=True)):
            if path.exists():
                continue
            donor = twins[1 - i]
            if r["answer"] != donor["decoy"] or donor["answer"] != r["decoy"]:
                raise ValueError("Invalid swap")
            scoring, lengths = score_questions(
                enc.target_tokenizer, question, [r["answer"], donor["answer"]]
            )
            rec = dict(r, donor_case=donor["case"], candidate_tokens=lengths)
            for arm, source in (("identity", i), ("conflict", 1 - i)):
                gpu_idle_for_us()
                full = enc.encode(
                    r["document"], questions=[question], source_rows=hidden[source]
                ).full
                a, b, generated = enc.answer_hf(full, [*scoring, question])
                text = generated["text"]
                rec[arm] = dict(
                    **log_scores([a, b], lengths),
                    text=text,
                    choice=classify(text, r["answer"], donor["answer"]),
                )
                del full
            write_json(path, rec)
            print(r["case"], rec["identity"]["choice"], rec["conflict"]["choice"], flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
