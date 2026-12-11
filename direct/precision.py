"""Fit and evaluate an answer-tuned lexical mapper for high-fidelity copying."""

import argparse
import json
from pathlib import Path
import random
import string

import torch

from challenge import make_one_letter_cases, render
from common import gpu_idle_for_us, write_json
from corpus import QUESTION, SHOPS, code
from direct.answer_fit import fresh_qa, rows_for_fit, score_generation, train
from direct.coverage import ID, dataset
from direct.data import squad
from direct.study import ModelPair, PAIRS, load_adapter


def records_for_fit():
    rng = random.Random(110021)
    used = set()
    rows = []
    for i in range(1024):
        names = list(SHOPS)
        rng.shuffle(names)
        asked = rng.choice(names)
        decoy = rng.choice([n for n in names if n != asked])
        values = {}
        for n in names:
            word = code(rng)
            while word in used:
                word = code(rng)
            values[n] = word
            used.add(word)
        if i % 4 != 3:
            pos = rng.choice((0, 1, 2, 4, 5, 6))
            original = values[asked]
            candidates = [
                original[:pos] + c + original[pos + 1 :]
                for c in string.ascii_uppercase
                if c != original[pos]
            ]
            values[decoy] = rng.choice([v for v in candidates if v not in used])
            used.add(values[decoy])
        if i % 8 < 5:
            doc = render(names, values)
        elif i % 8 < 7:
            doc = "Confirmation register\nDepot | Confirmation ID\n" + "\n".join(
                f"{name} | {values[name]}" for name in names
            )
        else:
            doc = "Dispatch update. " + " ".join(
                f"The {name} shipment has confirmation ID {values[name]}." for name in names
            )
        rows.append(
            dict(document=doc, question=QUESTION.replace("North", asked), label=values[asked])
        )
    rows.extend(
        dict(document=r["document"], question=r["question"], label=r["refs"][0])
        for r in squad("train", 256)
    )
    rng.shuffle(rows)
    return rows


def new_passages(seed=132097, exclude=()):
    seen = {r["document"] for r in squad("dev", 40) + fresh_qa()}
    seen.update(exclude)
    titles = {r["article"] for r in squad("dev", 48)[24:]}
    rng = random.Random(seed)
    rows = []
    payload = json.loads(Path(".cache/squad/dev-v1.1.json").read_bytes())
    for article in payload["data"]:
        if article["title"] not in titles:
            continue
        options = []
        for p in article["paragraphs"]:
            doc = p["context"]
            if (
                doc in seen
                or not doc.isascii()
                or not 45 <= len(doc.split()) <= 140
                or doc.strip() != doc
            ):
                continue
            for q in p["qas"]:
                refs = list(dict.fromkeys(a["text"] for a in q["answers"]))
                if refs and max(len(v.split()) for v in refs) <= 8:
                    options.append(
                        dict(
                            domain="squad",
                            task="qa",
                            case=q["id"],
                            article=article["title"],
                            refs=refs,
                            document=doc,
                            question=q["question"]
                            + " Reply with just the short answer from the passage.",
                        )
                    )
        rows.append(rng.choice(options))
    if len(rows) != 24:
        raise ValueError("Missing held-out articles")
    return rows


def cases(pair, seeds=(91081, 102101, 121021), qa_seed=132097, exclude=()):
    rows, used = [], set()
    for name, seed, count in (
        ("first", seeds[0], 32),
        ("repeat", seeds[1], 32),
        ("new_format", seeds[2], 8),
    ):
        batch = make_one_letter_cases(pair.st, pair.tt, count, seed)
        values = {v for r in batch for v in ID.findall(r["document"])}
        assert not used & values
        used.update(values)
        for r in batch:
            row = dict(
                r, case=name + "-" + r["case"], task=name, question=QUESTION, domain="identifier"
            )
            if name == "new_format":
                entries = r["document"].splitlines()[1:]
                notes = [
                    f"Reference {ID.search(entry).group()} belongs to the {entry.split()[0]} depot."
                    for entry in entries
                ]
                row.update(
                    document="Freight audit notes:\n" + "\n".join(notes),
                    answer=r["decoy"],
                    decoy=r["answer"],
                    question=QUESTION.replace("North", r["decoy_depot"]),
                )
            rows.append(row)
    return rows + new_passages(qa_seed, exclude)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", choices=PAIRS, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(110021)
    gpu_idle_for_us()
    pair = ModelPair(args.direction)
    assert not any(
        p.requires_grad for m in (pair.src.model, pair.dst.model) for p in m.parameters()
    )
    old = load_adapter(Path(f"results/answer-fit-{args.direction}/adapter.pt"), pair)
    base = load_adapter(Path(f"results/lexical-{args.direction}/cover.pt"), pair)
    assert base["lexical_mode"] == "cover" and old["answer_updates"] == 384
    rows, ev = records_for_fit(), cases(pair)
    assert len(rows) == 1280 and len(ev) == 312
    inherited, _, _ = dataset(pair)
    train_docs = set(inherited) | {r["document"] for r in rows + rows_for_fit()}
    assert not train_docs & {r["document"] for r in ev}
    assert not {v for d in train_docs for v in ID.findall(d)} & {
        v for r in ev for v in ID.findall(r["document"])
    }
    assert not {r["article"] for r in ev if r["domain"] == "squad"} & {
        r["article"] for r in squad("train", 256)
    }
    out = args.out
    folder = out / "rows"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        source=pair.src_name,
        target=pair.dst_name,
        seed=110021,
        training_examples=len(rows),
        rank=16,
        lexical_mode="cover",
        evaluation_cases=len(ev),
    )
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != cfg:
        raise ValueError("Configuration changed across resume")
    write_json(out / "config.json", cfg)
    path = out / "adapter.pt"
    if path.exists():
        tuned = load_adapter(path, pair)
    else:
        tuned = train(pair, base, rows, out)
        torch.save(tuned, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
    score_generation(
        pair, ev, folder, (("native", None), ("previous", old), ("tuned", tuned)), args.direction
    )
    print("COMPLETE", args.direction, flush=True)


if __name__ == "__main__":
    main()
