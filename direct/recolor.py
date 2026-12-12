"""Fit a per-head moment correction and fold it into the existing affine map."""

import argparse
from pathlib import Path
import torch
from speculative_encoding import prompts
from speculative_encoding.serving.hf_engine import answer_batch
from challenge import make_one_letter_cases
from corpus import QUESTION
from common import gpu_idle_for_us, score, write_json, score_questions, log_scores
from direct.data import study_data
from direct.pilot import block
from direct.study import ModelPair, PAIRS, load_adapter, adapter_features


def fold(w, b, mu_p, mu_y, transform):
    streams, heads, width = transform.shape[:3]
    weights = w.reshape(streams, w.shape[1], heads, width)
    folded = torch.einsum("siha,shab->sihb", weights, transform).reshape_as(w)
    offset = b.reshape(streams, heads, 1, width) - mu_p
    bias = (offset @ transform + mu_y).reshape_as(b)
    return folded, bias


def fit_correction(pair, adapter, docs, weights=None):
    w, b = adapter["maps"]["learned"]
    heads, width = pair.head.shape[-2:]
    shape = (w.shape[0], heads)
    p_sum = w.new_zeros(*shape, 1, width, dtype=torch.float64)
    y_sum = torch.zeros_like(p_sum)
    p_cov = w.new_zeros(*shape, width, width, dtype=torch.float64)
    y_cov = torch.zeros_like(p_cov)
    count = 0
    if weights is None:
        weights = [1] * len(docs)
    for doc, weight in zip(docs, weights, strict=True):
        gpu_idle_for_us()
        ss, x = pair.capture(doc)
        ts, y, _ = block(pair.dst, pair.tt, pair.th, doc)
        pred = adapter_features("learned", x, ss, ts, adapter) @ w + b
        for data, total, cov in ((pred, p_sum, p_cov), (y, y_sum, y_cov)):
            z = data.reshape(data.shape[0], len(ts), heads, width).transpose(1, 2).double()
            total.add_(z.sum(2, keepdim=True), alpha=weight)
            cov.add_(z.transpose(-1, -2) @ z, alpha=weight)
        count += len(ts) * weight
    mp, my = p_sum / count, y_sum / count
    cp = p_cov / count - mp.transpose(-1, -2) @ mp
    cy = y_cov / count - my.transpose(-1, -2) @ my
    eps = (cy.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True) * 0.01).clamp_min(1e-9)

    def power(cov, n):
        e, v = torch.linalg.eigh(cov)
        return (v * (e.clamp_min(0) + eps).pow(n).unsqueeze(-2)) @ v.transpose(-1, -2)

    t = (power(cp, -0.5) @ power(cy, 0.5)).float()
    corrected = fold(w, b, mp.float(), my.float(), t)
    result = {}
    for name, parity in (("keys", 0), ("values", 1)):
        weights, bias = w.clone(), b.clone()
        weights[parity::2] = corrected[0][parity::2]
        bias[parity::2] = corrected[1][parity::2]
        result[name] = {
            **adapter,
            "correction": name,
            "maps": {"learned": (weights, bias)},
            "source": pair.src_name,
            "target": pair.dst_name,
        }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", required=True, choices=PAIRS)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    gpu_idle_for_us()
    pair = ModelPair(args.direction)
    adapter = load_adapter(args.fit, pair)
    docs, _ = study_data(pair.st, pair.tt)
    folder = args.out / "rows"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {
        "direction": args.direction,
        "source": pair.src_name,
        "target": pair.dst_name,
        "test_seed": 6101,
        "stabilizer": 0.01,
    }
    import json

    if (args.out / "config.json").exists() and json.loads(
        (args.out / "config.json").read_text()
    ) != cfg:
        raise ValueError("Run directory belongs to another direction")
    write_json(args.out / "config.json", cfg)
    path = args.out / "corrections.pt"
    if path.exists():
        corrected = torch.load(path, map_location="cuda", weights_only=True)
    else:
        corrected = fit_correction(pair, adapter, docs)
        torch.save(corrected, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
    q = prompts.render_question(
        pair.tt,
        QUESTION,
        metric="free",
        model=pair.dst_name,
        max_tokens=32,
        sampling={"temperature": 0.0},
    )
    for r in make_one_letter_cases(pair.st, pair.tt, 8, 6101):
        path = folder / (r["case"] + ".json")
        if path.exists():
            continue
        gpu_idle_for_us()
        captured = pair.capture(r["document"])
        ts = pair.receiver_spans(r["document"])
        qs, lengths = score_questions(pair.tt, q, [r["answer"], r["decoy"]])
        rec = dict(r)
        for name, fit in (("native", None), ("learned", adapter), *corrected.items()):
            gpu_idle_for_us()
            prefix = None if fit is None else pair.map_cache(captured, ts, "learned", fit)
            ids = (
                pair.th + pair.tt.encode(r["document"], add_special_tokens=False)
                if fit is None
                else None
            )
            a, b, g = answer_batch(pair.dst, pair.tt, prefix, ids, [*qs, q])
            rec[name] = dict(**score(g["text"], r["answer"]), **log_scores([a, b], lengths))
        write_json(path, rec)
        print(args.direction, r["case"], flush=True)
    print("COMPLETE", args.direction, flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
