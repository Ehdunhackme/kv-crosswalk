"""Test broader manifest calibration with a frozen alignment gate."""

import argparse
import json
from pathlib import Path
import random
import re

import torch
from speculative_encoding import prompts
from speculative_encoding.serving.hf_engine import answer_batch

from challenge import render, make_one_letter_cases
from corpus import code, SHOPS, QUESTION
from common import gpu_idle_for_us, write_json
from direct.data import study_data, squad, qa_score
from direct.pilot import Ridge, block
from direct.recolor import fit_correction
from direct.study import ModelPair, PAIRS, aligned

ID = re.compile(r"[A-Z]{3}-[A-Z]{3}-[0-9]{2}")


def dataset(pair):
    previous, _ = study_data(pair.st, pair.tt)
    used = {v for doc in previous[:64] for v in ID.findall(doc)}
    assert len(used) == 144
    rng = random.Random(16001)
    added = []
    for _ in range(576):
        names = list(SHOPS)
        rng.shuffle(names)
        values = {}
        for name in names:
            value = code(rng)
            while value in used:
                value = code(rng)
            used.add(value)
            values[name] = value
        added.append(render(names, values))
    ids = [
        dict(r, domain="identifier", question=QUESTION, refs=[r["answer"]])
        for r in make_one_letter_cases(pair.st, pair.tt, 16, 17011)
    ]
    qa = squad("dev", 40)[20:]
    assert not used & {v for r in ids for v in ID.findall(r["document"])}
    assert len(used) == 3600 and not {r["article"] for r in qa} & {
        r["article"] for r in squad("train", 64)
    }
    docs = previous[:64] + added + previous[64:]
    return docs, [1] * 640 + [10] * 64, ids + qa


def calibrate(pair, old, docs, weights):
    theta = old["theta"]
    stats = None
    for i, (doc, wt) in enumerate(zip(docs, weights, strict=True)):
        gpu_idle_for_us()
        ss, x = pair.capture(doc)
        ts, y, _ = block(pair.dst, pair.tt, pair.th, doc)
        x = aligned("learned", x.to(torch.bfloat16).float(), ss, ts, theta)
        if stats is None:
            stats = Ridge(x.shape[0], x.shape[2], y.shape[2], x.device)
        stats.add(x, y.to(torch.bfloat16).float(), weight=wt)
        if (i + 1) % 128 == 0:
            print("Projection documents", i + 1, flush=True)
    uncorrected = {
        "source": pair.src_name,
        "target": pair.dst_name,
        "theta": theta,
        "maps": {"learned": stats.solve()},
    }
    del stats
    print("Fitting key correction", flush=True)
    return dict(
        fit_correction(pair, uncorrected, docs, weights)["keys"],
        correction="keys",
        calibration_ids=3600,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", choices=PAIRS, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    gpu_idle_for_us()
    pair = ModelPair(args.direction)
    previous = torch.load(args.reference, map_location="cuda", weights_only=True)["keys"]
    if (previous["source"], previous["target"]) != (pair.src_name, pair.dst_name):
        raise ValueError("Mismatched reference")
    docs, weights, cases = dataset(pair)
    out = args.out
    folder = out / "rows"
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(
        direction=args.direction,
        source=pair.src_name,
        target=pair.dst_name,
        seed=17011,
        extra_seed=16001,
        documents=len(docs),
        unique_training_ids=3600,
        natural_weight=10,
    )
    if (out / "config.json").is_file() and json.loads((out / "config.json").read_text()) != config:
        raise ValueError("Output directory belongs to another configuration")
    write_json(out / "config.json", config)
    ckpt = out / "adapter.pt"
    if ckpt.is_file():
        scaled = torch.load(ckpt, map_location="cuda", weights_only=True)
    else:
        scaled = calibrate(pair, previous, docs, weights)
        torch.save(scaled, ckpt.with_suffix(".tmp"))
        ckpt.with_suffix(".tmp").replace(ckpt)
    for row in cases:
        path = folder / (row["case"] + ".json")
        if path.exists():
            continue
        gpu_idle_for_us()
        captured = pair.capture(row["document"])
        ts = pair.receiver_spans(row["document"])
        q = prompts.render_question(
            pair.tt,
            row["question"],
            metric="free",
            model=pair.dst_name,
            max_tokens=32,
            sampling={"temperature": 0.0},
        )
        result = dict(row)
        for arm, fit in (("native", None), ("previous", previous), ("expanded", scaled)):
            gpu_idle_for_us()
            prefix = pair.map_cache(captured, ts, "learned", fit) if fit is not None else None
            ids = (
                pair.th + pair.tt.encode(row["document"], add_special_tokens=False)
                if fit is None
                else None
            )
            text = answer_batch(pair.dst, pair.tt, prefix, ids, [q])[0]["text"]
            if row["domain"] == "identifier":
                found = ID.search(text)
                result[arm] = dict(
                    text=text,
                    strict=text.strip() == row["answer"],
                    first=bool(found and found.group() == row["answer"]),
                )
            else:
                result[arm] = dict(text=text, **qa_score(text, row["refs"]))
        write_json(path, result)
        print("Scored", args.direction, row["case"], flush=True)
    assert {p.stem for p in folder.glob("*.json")} == {r["case"] for r in cases}
    print("COMPLETE", args.direction, flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
