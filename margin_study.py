"""Compare a target's preference for two nearly identical IDs across cache paths."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from speculative_encoding.api import SpeculativeEncoder
from speculative_encoding.models import CATALOG

from benchmark import REV, SOURCE, TARGET, gpu_idle_for_us, score, write_json
from challenge import inspect_id, make_one_letter_cases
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
            records.append(f"Archive {index * 8 + slot + 1:02d}. Bay {index + 1}-{slot + 1}. Confirmation ID: {value}.")
        records.append(depot)
    return "\n".join(records)


def score_questions(tokenizer, question, candidates):
    questions = []
    lengths = []
    for candidate in candidates:
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if not ids or tokenizer.decode(ids) != candidate:
            raise ValueError(f"Candidate does not round-trip: {candidate}")
        item = question.to_dict()
        item.update(metric="nll", continuation_ids=list(question.after_ids) + ids, max_tokens=0)
        questions.append(item)
        lengths.append(len(ids))
    return questions, lengths


def log_scores(responses, lengths):
    values = [-float(item["nll"]) * length for item, length in zip(responses, lengths, strict=True)]
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite sequence log probability")
    return {"correct_logp": values[0], "decoy_logp": values[1], "margin": values[0] - values[1]}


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
    config = dict(protocol=1, seed=args.seed, layouts=args.pairs, conditions=CONDITIONS,
                  source=SOURCE, target=TARGET, base_revisions={m: CATALOG[m].revision for m in (SOURCE, TARGET)},
                  translator_revision=REV, torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                  question=QUESTION, blind_document=BLIND)
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != json.loads(json.dumps(config)):
        raise ValueError("Output directory already contains a different configuration")
    write_json(config_path, config)
    checkpoint = Path(snapshot_download("RampPublic/speculative-encoding", revision=REV, local_files_only=True))
    enc = SpeculativeEncoder.from_pretrained(checkpoint / "translator", source=SOURCE, target=TARGET,
                                              device="cuda", level=0)
    tokenizers = (enc.source_tokenizer, enc.target_tokenizer)
    cases = make_one_letter_cases(*tokenizers, args.pairs, args.seed)
    question = enc.question(QUESTION, metric="free", max_tokens=24, sampling={"temperature": 0.0, "seed": args.seed})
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
            blind_table[candidates[::-1]] = dict(correct_logp=blind_scores["decoy_logp"],
                                                  decoy_logp=blind_scores["correct_logp"],
                                                  margin=-blind_scores["margin"])
        for condition in CONDITIONS:
            path = rows / f"{case['case']}-{condition}.json"
            if path.exists():
                continue
            gpu_idle_for_us()
            doc = case["document"] if condition == "short" else add_archive(case, args.seed)
            boundaries = inspect_id(tokenizers, doc, "North", case["answer"])
            if [sorted(v) for v in boundaries] != [case["source_boundaries"], case["target_boundaries"]]:
                raise ValueError("Archive changed the ID boundary condition")
            counts = [len(t.encode(doc, add_special_tokens=False)) for t in tokenizers]
            if counts[0] > enc.config["max_doc_tokens"]:
                raise ValueError("Document would be truncated")
            full = enc.encode(doc, questions=[question]).full
            rec = dict(case, document=doc, condition=condition, source_tokens=counts[0], target_tokens=counts[1],
                       candidate_tokens=lengths, blind=blind_table[candidates])
            for arm in ("native", "translated"):
                correct, decoy, generated = enc.answer_hf(full, [*scoring, question], native=arm=="native")
                rec[arm] = dict(**log_scores([correct, decoy], lengths), **score(generated["text"], case["answer"]))
            write_json(path, rec)
            print(f"{path.stem} {rec['native']['margin']:.2f} {rec['translated']['margin']:.2f}", flush=True)
            del full
    if len(list(rows.glob("*.json"))) != 8 * args.pairs:
        raise ValueError("Incorrect number of output rows")
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
