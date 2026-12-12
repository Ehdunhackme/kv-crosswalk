"""Identify which parts of a mapped cache limit exact ID copying."""

import argparse
import json
from pathlib import Path
import random
import re

import torch
from speculative_encoding import prompts
from speculative_encoding.serving.hf_engine import answer_batch
from challenge import make_one_letter_cases
from common import gpu_idle_for_us, write_json, score, score_questions, log_scores
from corpus import QUESTION
from direct.pilot import cache_tensor
from direct.study import ModelPair, PAIRS, load_adapter

ARMS = ("mapped", "native", "native_keys", "native_values", "two_ids", "control_positions")


def masks(row, spans):
    matches = list(re.finditer(r"[A-Z]{3}-[A-Z]{3}-[0-9]{2}", row["document"]))

    def hit(span, match):
        return min(span[1], match.end()) > max(span[0], match.start())

    selected = [
        i
        for i, span in enumerate(spans)
        if any(m.group() in (row["answer"], row["decoy"]) and hit(span, m) for m in matches)
    ]
    others = [i for i, span in enumerate(spans) if not any(hit(span, m) for m in matches)]
    rng = random.Random(48000 + row["pair"])
    if not selected or len(selected) > len(others):
        raise ValueError("Unable to match control position count")
    return selected, sorted(rng.sample(others, len(selected)))


def experiment(pair, adapter, row):
    ts = pair.receiver_spans(row["document"])
    base = pair.map_cache(pair.capture(row["document"]), ts, "learned", adapter)
    h = len(pair.th)
    native = cache_tensor(
        pair.dst, pair.th + pair.tt.encode(row["document"], add_special_tokens=False)
    )
    ids, ctrl = masks(row, ts)
    rec = dict(row, selected_rows=ids, control_rows=ctrl)
    q = prompts.render_question(
        pair.tt,
        QUESTION,
        metric="free",
        model=pair.dst_name,
        max_tokens=32,
        sampling={"temperature": 0.0},
    )
    qs, lengths = score_questions(pair.tt, q, [row["answer"], row["decoy"]])
    for method in ARMS:
        gpu_idle_for_us()
        prefix = base.clone()
        if method == "native":
            prefix[:, :, h:] = native[:, :, h:]
        elif method == "native_keys":
            prefix[:, 0, h:] = native[:, 0, h:]
        elif method == "native_values":
            prefix[:, 1, h:] = native[:, 1, h:]
        elif method in ("two_ids", "control_positions"):
            pos = [h + i for i in (ids if method == "two_ids" else ctrl)]
            prefix[:, :, pos] = native[:, :, pos]
        a, b, g = answer_batch(pair.dst, pair.tt, prefix, None, [*qs, q])
        rec[method] = dict(**score(g["text"], row["answer"]), **log_scores([a, b], lengths))
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", required=True, choices=PAIRS)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    gpu_idle_for_us()
    pair = ModelPair(args.direction)
    adapter = load_adapter(args.fit, pair)
    folder = args.out / "rows"
    folder.mkdir(parents=True, exist_ok=True)
    conf = dict(
        seed=4021,
        direction=args.direction,
        source=pair.src_name,
        target=pair.dst_name,
        method="learned",
    )
    if (args.out / "config.json").exists() and json.loads(
        (args.out / "config.json").read_text()
    ) != conf:
        raise ValueError("Output belongs to another direction")
    write_json(args.out / "config.json", conf)
    for r in make_one_letter_cases(pair.st, pair.tt, 4, 4021):
        path = folder / (r["case"] + ".json")
        if path.exists():
            continue
        gpu_idle_for_us()
        write_json(path, experiment(pair, adapter, r))
        print(args.direction, r["case"], flush=True)
    print("COMPLETE", args.direction, flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
