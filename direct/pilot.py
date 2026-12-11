"""Calibrate and evaluate a pair-specific, source-KV-only translator on an H100."""

import argparse
import json
from pathlib import Path

import torch
from speculative_encoding import prompts
from speculative_encoding.models import load_model, CATALOG
from speculative_encoding.serving.hf_engine import answer_batch

from common import SOURCE, TARGET, gpu_idle_for_us, write_json, score
from corpus import make_cases, QUESTION
from challenge import make_one_letter_cases
from direct.alignment import align, byte_spans
from common import score_questions, log_scores

METHODS = ("last", "pool")


def cache_tensor(model, ids):
    cache = model.native_prefix(torch.tensor(ids, device=model.device))
    layers = []
    for layer in cache.layers:
        k, v = layer.keys[0].transpose(0, 1), layer.values[0].transpose(0, 1)
        layers.append(torch.stack([k, v]))
    return torch.stack(layers)


def rope(model, keys, first, inverse):
    n = keys.shape[1]
    positions = torch.arange(first, first + n, device=model.device)[None]
    cos, sin = model.decoder.rotary_emb(
        torch.empty(1, device=model.device, dtype=model.dtype), positions
    )
    cos, sin = (t.float().view(1, n, 1, -1) for t in (cos, sin))
    a, b = keys.chunk(2, dim=-1)
    rotated = torch.cat([-b, a], dim=-1)
    if inverse:
        return (keys * cos - rotated * sin) / (cos.square() + sin.square())
    return keys * cos + rotated * sin


def block(model, tokenizer, header, document):
    tokenized = tokenizer(document, add_special_tokens=False, return_offsets_mapping=True)
    spans = byte_spans(document, tokenized["offset_mapping"])
    raw = cache_tensor(model, header + tokenized["input_ids"])[:, :, len(header) :].contiguous()
    values = raw.float()
    values[:, 0] = rope(model, values[:, 0], len(header), True)
    return spans, values.flatten(3).flatten(0, 1), raw


def align_matrix(source, target, method, device):
    rows = align(source, target, method)
    matrix = torch.zeros(len(target), len(source))
    for i, row in enumerate(rows):
        for j, w in row:
            matrix[i, j] = w
    return matrix.to(device)


class Ridge:
    def __init__(self, streams, width, target_width, device):
        self.gram = torch.zeros(streams, width, width, device=device)
        self.cross = torch.zeros(streams, width, target_width, device=device)
        self.sx = self.gram.new_zeros(streams, 1, width)
        self.sy = self.cross.new_zeros(streams, 1, target_width)
        self.count = 0

    def add(self, x, y, weight=1):
        self.gram.baddbmm_(x.transpose(1, 2), x, alpha=weight)
        self.cross.baddbmm_(x.transpose(1, 2), y, alpha=weight)
        self.sx.add_(x.sum(1, keepdim=True), alpha=weight)
        self.sy.add_(y.sum(1, keepdim=True), alpha=weight)
        self.count += x.shape[1] * weight

    def solve(self):
        mx, my = self.sx / self.count, self.sy / self.count
        self.gram.baddbmm_(self.sx.transpose(1, 2), mx, alpha=-1)
        self.cross.baddbmm_(self.sx.transpose(1, 2), my, alpha=-1)
        diagonal = self.gram.diagonal(dim1=-2, dim2=-1)
        diagonal.add_(0.01 * diagonal.mean(-1, keepdim=True).clamp_min(1e-8))
        weights = torch.linalg.solve(self.gram, self.cross)
        return weights, my - mx @ weights


def translate(source_features, source_spans, target_spans, method, fitted, target, header):
    x = align_matrix(source_spans, target_spans, method, target.device) @ source_features
    weights, bias = fitted
    y = x @ weights + bias
    layers, _, hlen, heads, width = header.shape
    y = y.reshape(layers, 2, len(target_spans), heads, width)
    y[:, 0] = rope(target, y[:, 0], hlen, False)
    return torch.cat([header, y.to(header.dtype)], dim=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    gpu_idle_for_us()
    device = torch.device("cuda")
    source, st = load_model(SOURCE, device=device)
    target, tt = load_model(TARGET, device=device)
    models = [(source, st), (target, tt)]
    headers = [
        t.encode(prompts.chat_layout(t, "system").header, add_special_tokens=False)
        for m, t in models
    ]
    head = cache_tensor(target, headers[1])
    layers = len(target.layers)
    depth = [round(i * (len(source.layers) - 1) / (layers - 1)) for i in range(layers)]
    streams = torch.tensor([2 * d + j for d in depth for j in (0, 1)], device=device)
    train = make_cases(st, tt, 12, 831)
    test = make_one_letter_cases(st, tt, 8, 1201)
    assert not {r["document"] for r in train} & {r["document"] for r in test}
    assert not {r["answer"] for r in train} & {r["answer"] for r in test}
    config = dict(
        source=SOURCE,
        target=TARGET,
        revisions={k: CATALOG[k].revision for k in [SOURCE, TARGET]},
        training_documents=len(train),
        training_seed=831,
        test_seed=1201,
        depth=depth,
        penalty=0.01,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        methods=list(METHODS),
    )
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output directory belongs to a different run")
    write_json(config_path, config)
    param_path = out / "mapper.pt"
    if param_path.exists():
        fitted = torch.load(param_path, map_location=device, weights_only=True)
    else:
        stats = {}
        for idx, r in enumerate(train):
            gpu_idle_for_us()
            ss, x, _ = block(source, st, headers[0], r["document"])
            ts, y, _ = block(target, tt, headers[1], r["document"])
            x = x[streams]
            for method in METHODS:
                if method not in stats:
                    stats[method] = Ridge(x.shape[0], x.shape[2], y.shape[2], device)
                aligned = align_matrix(ss, ts, method, device) @ x
                stats[method].add(aligned, y)
            if (idx + 1) % 8 == 0:
                print("Calibration", idx + 1, flush=True)
        fitted = {m: v.solve() for m, v in stats.items()}
        torch.save(fitted, param_path.with_suffix(".tmp"))
        param_path.with_suffix(".tmp").replace(param_path)
        del stats
    q = prompts.render_question(
        tt, QUESTION, model=TARGET, metric="free", max_tokens=24, sampling={"temperature": 0.0}
    )
    rowdir = out / "rows"
    rowdir.mkdir(exist_ok=True)
    for r in test:
        path = rowdir / (r["case"] + ".json")
        if path.exists():
            continue
        gpu_idle_for_us()
        ss, x, _ = block(source, st, headers[0], r["document"])
        ts = byte_spans(
            r["document"],
            tt(r["document"], add_special_tokens=False, return_offsets_mapping=True)[
                "offset_mapping"
            ],
        )
        mapped = {m: translate(x[streams], ss, ts, m, fitted[m], target, head) for m in METHODS}
        _, _, native_doc = block(target, tt, headers[1], r["document"])
        prefix_ids = headers[1] + tt.encode(r["document"], add_special_tokens=False)
        questions, lengths = score_questions(tt, q, [r["answer"], r["decoy"]])
        rec = dict(
            r,
            source_rows=len(ss),
            target_rows=len(ts),
            pooled_rows=sum(len(row) > 1 for row in align(ss, ts, "pool")),
        )
        for arm, prefix, ids in [
            ("native", None, prefix_ids),
            ("header", head, None),
            *((m, mapped[m], None) for m in METHODS),
        ]:
            gpu_idle_for_us()
            a, b, generation = answer_batch(target, tt, prefix, ids, [*questions, q])
            rec[arm] = dict(**score(generation["text"], r["answer"]), **log_scores([a, b], lengths))
            if arm in METHODS:
                error = (
                    (prefix[:, :, head.shape[2] :].float() - native_doc.float())
                    .square()
                    .sum((0, 2, 3, 4))
                )
                scale = native_doc.float().square().sum((0, 2, 3, 4))
                rec[arm]["relative_squared_error_kv"] = (error / scale).tolist()
        write_json(path, rec)
        print(r["case"], *(rec[a]["strict"] for a in ("native", "last", "pool")), flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
