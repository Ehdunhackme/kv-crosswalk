"""Refine the forward lexical adapter on paired facts and incorrect next-token penalties."""

import argparse
import json
from pathlib import Path
import random
import torch

from challenge import make_one_letter_cases
from common import gpu_idle_for_us, write_json
from corpus import QUESTION
from direct.answer_fit import rows_for_fit, train, score_generation
from direct.coverage import dataset, ID
from direct.coverage_report import read_rows
from direct.data import squad
from direct.precision import records_for_fit, cases
from direct.study import ModelPair, load_adapter


def training_rows(pair):
    rng = random.Random(140051)
    rows = []
    for r in make_one_letter_cases(pair.st, pair.tt, 192, 140051):
        other = (r["pair"] + int(r["group"] == "aligned")) % 2 == 0
        answer, decoy = (r["decoy"], r["answer"]) if other else (r["answer"], r["decoy"])
        alternatives = [decoy]
        positions = [j for j in (0, 1, 4, 5) if answer[j] != answer[j + 1]]
        if positions:
            j = rng.choice(positions)
            wrong = answer[:j] + answer[j + 1] + answer[j] + answer[j + 2 :]
            if wrong != decoy:
                alternatives.append(wrong)
        rows.append(
            dict(
                document=r["document"],
                question=QUESTION.replace("North", r["decoy_depot"]) if other else QUESTION,
                label=answer,
                negatives=alternatives,
            )
        )
    rows.extend(
        dict(document=r["document"], question=r["question"], label=r["refs"][0])
        for r in squad("train", 256)
    )
    rng.shuffle(rows)
    return rows


def ids(docs):
    return {v for doc in docs for v in ID.findall(doc)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(140051)
    gpu_idle_for_us()
    pair = ModelPair("forward")
    assert not any(
        p.requires_grad for m in (pair.src.model, pair.dst.model) for p in m.parameters()
    )
    base = load_adapter(Path("results/precision-forward/adapter.pt"), pair)
    assert base["answer_updates"] == 1280 and base["lexical_mode"] == "cover"
    previous = read_rows(Path("results/precision-forward/rows")) + read_rows(
        Path("evidence/answer-fit/forward.jsonl")
    )
    known = {r["document"] for r in previous}
    rows = training_rows(pair)
    ev = cases(pair, (150041, 160073, 170029), 180043, known)
    new_docs = {r["document"] for r in rows}
    assert not ids(known) & ids(new_docs)
    assert not known & new_docs
    inherited, _, _ = dataset(pair)
    inherited = set(inherited) | {r["document"] for r in records_for_fit() + rows_for_fit()}
    test_docs = {r["document"] for r in ev}
    assert not ids(known | new_docs | inherited) & ids(test_docs)
    assert not (known | new_docs | inherited) & test_docs
    assert len(rows) == 1024 and len(ev) == 312
    out = args.out
    folder = out / "rows"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        source=base["source"],
        target=base["target"],
        seed=140051,
        training_examples=1024,
        preceding_updates=1280,
        lexical_mode="cover",
        rank=16,
        negative_weight=0.25,
        evaluation_cases=len(ev),
    )
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != cfg:
        raise ValueError("Resume configuration mismatch")
    write_json(out / "config.json", cfg)
    ckpt = out / "adapter.pt"
    if ckpt.exists():
        tuned = load_adapter(ckpt, pair)
    else:
        tuned = train(pair, base, rows, out, peak_lr=0.00025, end_lr=0.00005, negative_weight=0.25)
        tuned["preceding_updates"] = 1280
        torch.save(tuned, ckpt.with_suffix(".tmp"))
        ckpt.with_suffix(".tmp").replace(ckpt)
    score_generation(
        pair, ev, folder, (("native", None), ("previous", base), ("tuned", tuned)), "forward"
    )
    print("COMPLETE contrast", flush=True)


if __name__ == "__main__":
    main()
