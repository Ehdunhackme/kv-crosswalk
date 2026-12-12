"""Evaluate the frozen key correction on a fresh seed and the original QA sample."""

import argparse
import json
from pathlib import Path
import torch
from speculative_encoding import prompts
from speculative_encoding.serving.hf_engine import answer_batch
from common import gpu_idle_for_us, write_json, score_questions, log_scores, score
from corpus import QUESTION
from challenge import make_one_letter_cases
from direct.data import squad, qa_score
from direct.study import ModelPair, PAIRS, load_adapter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", choices=PAIRS, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--corrections", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    gpu_idle_for_us()
    pair = ModelPair(args.direction)
    learned = load_adapter(args.fit, pair)
    corrected = torch.load(args.corrections, map_location="cuda", weights_only=True)["keys"]
    assert (corrected["source"], corrected["target"]) == (pair.src_name, pair.dst_name)
    folder = args.out / "rows"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        seed=8107,
        direction=args.direction,
        source=pair.src_name,
        target=pair.dst_name,
        squad_dev_seed=942,
    )
    if (args.out / "config.json").exists() and json.loads(
        (args.out / "config.json").read_text()
    ) != cfg:
        raise ValueError("Mismatched configuration")
    write_json(args.out / "config.json", cfg)
    cases = [
        dict(r, domain="identifier", question=QUESTION, refs=[r["answer"]])
        for r in make_one_letter_cases(pair.st, pair.tt, 16, 8107)
    ] + squad("dev", 20)
    for r in cases:
        path = folder / (r["case"] + ".json")
        if path.exists():
            continue
        gpu_idle_for_us()
        q = prompts.render_question(
            pair.tt,
            r["question"],
            metric="free",
            model=pair.dst_name,
            max_tokens=32,
            sampling={"temperature": 0.0},
        )
        capture = pair.capture(r["document"])
        ts = pair.receiver_spans(r["document"])
        batch = [q]
        if r["domain"] == "identifier":
            qs, lengths = score_questions(pair.tt, q, [r["answer"], r["decoy"]])
            batch = [*qs, q]
        rec = dict(r)
        for arm, fit in (("native", None), ("learned", learned), ("keys", corrected)):
            gpu_idle_for_us()
            prefix = None if fit is None else pair.map_cache(capture, ts, "learned", fit)
            ids = (
                pair.th + pair.tt.encode(r["document"], add_special_tokens=False)
                if fit is None
                else None
            )
            res = answer_batch(pair.dst, pair.tt, prefix, ids, batch)
            text = res[-1]["text"]
            rec[arm] = (
                dict(**score(text, r["answer"]), **log_scores(res[:-1], lengths))
                if r["domain"] == "identifier"
                else dict(text=text, **qa_score(text, r["refs"]))
            )
        write_json(path, rec)
        print(args.direction, r["case"], flush=True)
    print("COMPLETE", args.direction, flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
