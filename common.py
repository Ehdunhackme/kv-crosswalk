"""Shared scoring, experiment I/O and GPU checks."""

import json
import math
import os
import re
import subprocess

SOURCE, TARGET = "ministral3-8b", "qwen3-14b"
REV = "eec4d43036a15035817418be2e4591b8e42a06cf"
ID_PATTERN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{3}-[A-Z]{3}-[0-9]{2}(?![A-Za-z0-9])")


def gpu_idle_for_us():
    out = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    foreign = [s for s in out.splitlines() if s.strip().isdigit() and int(s.strip()) != os.getpid()]
    if foreign:
        raise RuntimeError(
            f"Other compute processes on GPU 0: {foreign}. Exiting at a resumable boundary."
        )


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def score(text, answer):
    return {
        "text": text,
        "strict": text.strip() == answer,
        "unique_id": ID_PATTERN.findall(text) == [answer],
    }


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
