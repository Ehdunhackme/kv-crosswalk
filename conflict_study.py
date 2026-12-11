"""Cross two same-layout documents at the public source-row injection boundary."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from speculative_encoding.api import SpeculativeEncoder
from speculative_encoding.models import CATALOG

from benchmark import REV, SOURCE, TARGET, gpu_idle_for_us, write_json
from challenge import make_one_letter_cases
from corpus import QUESTION
from margin_study import log_scores, score_questions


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
    config = dict(protocol=1, seed=args.seed, layouts=args.pairs, source=SOURCE, target=TARGET,
                  base_revisions={m: CATALOG[m].revision for m in (SOURCE, TARGET)}, translator_revision=REV,
                  torch=str(torch.__version__), device=torch.cuda.get_device_name(), question=QUESTION)
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output directory already contains a different configuration")
    write_json(config_path, config)
    checkpoint = Path(snapshot_download("RampPublic/speculative-encoding", revision=REV, local_files_only=True))
    enc = SpeculativeEncoder.from_pretrained(checkpoint / "translator", source=SOURCE, target=TARGET,
                                              device="cuda", level=0)
    ts = (enc.source_tokenizer, enc.target_tokenizer)
    question = enc.question(QUESTION, metric="free", max_tokens=24, sampling={"temperature": 0.0, "seed": args.seed})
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
            donor = twins[1-i]
            if r["answer"] != donor["decoy"] or donor["answer"] != r["decoy"]:
                raise ValueError("Invalid swap")
            scoring, lengths = score_questions(enc.target_tokenizer, question, [r["answer"], donor["answer"]])
            rec = dict(r, donor_case=donor["case"], candidate_tokens=lengths)
            for arm, source in (("identity", i), ("conflict", 1-i)):
                gpu_idle_for_us()
                full = enc.encode(r["document"], questions=[question], source_rows=hidden[source]).full
                a, b, generated = enc.answer_hf(full, [*scoring, question])
                text = generated["text"]
                rec[arm] = dict(**log_scores([a, b], lengths), text=text,
                                choice=classify(text, r["answer"], donor["answer"]))
                del full
            write_json(path, rec)
            print(r["case"], rec["identity"]["choice"], rec["conflict"]["choice"], flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
