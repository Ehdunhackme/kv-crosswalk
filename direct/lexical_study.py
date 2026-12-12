"""Compare causal and completed-prompt lexical KV paths on disjoint cases."""

import argparse
from pathlib import Path
import json
import re

import torch
from speculative_encoding import prompts
from speculative_encoding.serving.hf_engine import answer_batch

from challenge import make_one_letter_cases
from corpus import QUESTION
from common import gpu_idle_for_us, write_json
from direct.coverage import dataset
from direct.data import qa_score
from direct.lexical import lexical_rows, append_lexical
from direct.pilot import Ridge, block
from direct.recolor import fit_correction
from direct.study import PAIRS, ModelPair, aligned, load_adapter

MODES = ("causal", "cover")
ID = re.compile(r"[A-Z]{3}-[A-Z]{3}-[0-9]{2}")


def feature_scales(pair, docs, gate):
    context_sum = 0
    lexical_sum = {m: 0 for m in MODES}
    for doc in docs[:16] + docs[-16:]:
        gpu_idle_for_us()
        ss, x = pair.capture(doc)
        ts = pair.receiver_spans(doc)
        c = aligned("learned", x, ss, ts, gate)
        context_sum = context_sum + c.square().sum((1, 2))
        for m in MODES:
            lexical_sum[m] = lexical_sum[m] + lexical_rows(x, ss, ts, m).square().sum()
    return {m: (context_sum / lexical_sum[m].clamp_min(1e-9)).sqrt()[:, None, None] for m in MODES}


def fit_maps(pair, baseline, docs, weights, folder):
    gate = baseline["theta"]
    scales = feature_scales(pair, docs, gate)
    stats = {}
    for i, (doc, weight) in enumerate(zip(docs, weights, strict=True)):
        gpu_idle_for_us()
        ss, x = pair.capture(doc)
        x = x.to(torch.bfloat16).float()
        ts, y, _ = block(pair.dst, pair.tt, pair.th, doc)
        y = y.to(torch.bfloat16).float()
        ctx = aligned("learned", x, ss, ts, gate)
        for mode in MODES:
            feat = append_lexical(ctx, x, ss, ts, mode, scales[mode])
            if mode not in stats:
                stats[mode] = Ridge(x.shape[0], feat.shape[-1], y.shape[-1], x.device)
            stats[mode].add(feat, y, weight=weight)
        if (i + 1) % 128 == 0:
            print("Lexical fit", i + 1, flush=True)
    for mode in MODES:
        ridge = stats.pop(mode)
        fit = dict(
            theta=gate,
            maps={"learned": ridge.solve()},
            source=pair.src_name,
            target=pair.dst_name,
            lexical_mode=mode,
            lexical_scale=scales[mode],
            calibration_ids=3600,
        )
        del ridge
        print("Correcting", mode, flush=True)
        fixed = fit_correction(pair, fit, docs, weights)["keys"]
        temp = folder / (mode + ".tmp")
        torch.save(fixed, temp)
        temp.replace(folder / (mode + ".pt"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", choices=PAIRS, required=True)
    p.add_argument(
        "--shipped",
        type=Path,
        help="Shipped correction bundle; defaults to the direction-specific release under results/",
    )
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument(
        "--frozen-from",
        type=Path,
        help="Run the prespecified ID-only replication using completed fits",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    gpu_idle_for_us()
    pair = ModelPair(args.direction)
    baseline = load_adapter(args.reference, pair)
    docs, weights, previous = dataset(pair)
    seed = 38053 if args.frozen_from else 29009
    tasks = [
        dict(r, domain="identifier", question=QUESTION, refs=[r["answer"]])
        for r in make_one_letter_cases(pair.st, pair.tt, 16, seed)
    ]
    new_ids = {v for r in tasks for v in ID.findall(r["document"])}
    assert not new_ids & {v for doc in docs for v in ID.findall(doc)}
    assert not new_ids & {v for r in previous for v in ID.findall(r["document"])}
    if args.frozen_from:
        old_ids = {
            v
            for r in make_one_letter_cases(pair.st, pair.tt, 16, 29009)
            for v in ID.findall(r["document"])
        }
        assert not new_ids & old_ids
    else:
        tasks += [r for r in previous if r["domain"] == "squad"]
    out = args.out
    rows = out / "rows"
    rows.mkdir(parents=True, exist_ok=True)
    config = dict(
        direction=args.direction,
        source=pair.src_name,
        target=pair.dst_name,
        seed=seed,
        calibration_ids=3600,
    )
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != config:
        raise ValueError("Mismatched run directory")
    write_json(out / "config.json", config)
    fit_folder = args.frozen_from or out
    if not args.frozen_from and not all((out / (m + ".pt")).exists() for m in MODES):
        fit_maps(pair, baseline, docs, weights, out)
    shipped_path = args.shipped or Path(f"results/recolor-{args.direction}/corrections.pt")
    shipped = torch.load(shipped_path, map_location="cuda", weights_only=True)["keys"]
    if (shipped["source"], shipped["target"]) != (pair.src_name, pair.dst_name):
        raise ValueError("Shipped reference direction differs")
    methods = {
        "native": None,
        "shipped": shipped,
        "baseline": baseline,
        **{m: load_adapter(fit_folder / (m + ".pt"), pair) for m in MODES},
    }
    for row in tasks:
        path = rows / (row["case"] + ".json")
        if path.exists():
            continue
        gpu_idle_for_us()
        capture = pair.capture(row["document"])
        ts = pair.receiver_spans(row["document"])
        q = prompts.render_question(
            pair.tt,
            row["question"],
            model=pair.dst_name,
            metric="free",
            max_tokens=32,
            sampling={"temperature": 0.0},
        )
        result = dict(row)
        for arm, fit in methods.items():
            gpu_idle_for_us()
            prefix = None if fit is None else pair.map_cache(capture, ts, "learned", fit)
            ids = (
                pair.th + pair.tt.encode(row["document"], add_special_tokens=False)
                if fit is None
                else None
            )
            text = answer_batch(pair.dst, pair.tt, prefix, ids, [q])[0]["text"]
            if row["domain"] == "identifier":
                hit = ID.search(text)
                result[arm] = dict(
                    text=text,
                    strict=text.strip() == row["answer"],
                    first=bool(hit and hit.group() == row["answer"]),
                )
            else:
                result[arm] = dict(text=text, **qa_score(text, row["refs"]))
        write_json(path, result)
        print("Scored", args.direction, row["case"], flush=True)
    if {p.stem for p in rows.glob("*.json")} != {r["case"] for r in tasks}:
        raise ValueError("Incomplete cohort")
    print("COMPLETE", args.direction, flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
