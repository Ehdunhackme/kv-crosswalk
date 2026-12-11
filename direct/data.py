"""Select disjoint calibration and test material for direct cache translation."""

import hashlib
import json
from pathlib import Path
import random
import re
import string
import urllib.request
from collections import Counter

from challenge import make_one_letter_cases
from corpus import make_cases, QUESTION

HASHES = {
    "train": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955",
    "dev": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
}


def squad(split, count):
    path = Path(".cache/squad") / (split + "-v1.1.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/" + path.name
        data = urllib.request.urlopen(url, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != HASHES[split]:
            raise ValueError("Unexpected SQuAD download")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[split]:
        raise ValueError("SQuAD data hash mismatch")
    articles = json.loads(data)["data"]
    rng = random.Random(941 if split == "train" else 942)
    rng.shuffle(articles)
    selected = []
    for article in articles:
        options = []
        for para in article["paragraphs"]:
            doc = para["context"]
            if not doc.isascii() or not 45 <= len(doc.split()) <= 140 or doc.strip() != doc:
                continue
            for qa in para["qas"]:
                refs = list(dict.fromkeys(a["text"] for a in qa["answers"]))
                if refs and max(len(ref.split()) for ref in refs) <= 8:
                    options.append(
                        dict(
                            case=qa["id"],
                            domain="squad",
                            article=article["title"],
                            document=doc,
                            question=qa["question"]
                            + " Reply with just the short answer from the passage.",
                            refs=refs,
                        )
                    )
        if options:
            selected.append(rng.choice(options))
        if len(selected) == count:
            return selected
    raise ValueError("Insufficient eligible articles")


def study_data(st, tt):
    ids = make_cases(st, tt, 16, 1409)
    natural = squad("train", 64)
    test = [
        dict(r, domain="identifier", question=QUESTION, refs=[r["answer"]])
        for r in make_one_letter_cases(st, tt, 8, 2027)
    ]
    qa = squad("dev", 20)
    assert not {r["article"] for r in qa} & {r["article"] for r in natural}
    train = [r["document"] for r in ids + natural]
    assert len(set(train)) == 128 and not set(train) & {r["document"] for r in test + qa}
    assert not {r["answer"] for r in ids} & {r["answer"] for r in test}
    return train, test + qa


def normalized(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def qa_score(text, refs):
    p = normalized(text)

    def f1(r):
        if not p or not r:
            return float(p == r)
        return 2 * sum((Counter(p) & Counter(r)).values()) / (len(p) + len(r))

    gold = [normalized(r) for r in refs]
    return {"em": any(p == r for r in gold), "f1": max(f1(r) for r in gold)}
