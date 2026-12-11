"""Fit and evaluate a source-KV-only cache adapter in either measured direction."""

import argparse
import json
from pathlib import Path
import time

import torch
from speculative_encoding import prompts
from speculative_encoding.models import CATALOG, load_model
from speculative_encoding.serving.hf_engine import answer_batch

from common import SOURCE, TARGET, gpu_idle_for_us, write_json, score
from direct.alignment import byte_spans
from direct.data import HASHES, study_data, qa_score
from direct.gate import fit_gate, observations, soft_rows
from direct.pilot import Ridge, align_matrix, block, cache_tensor, rope
from common import score_questions, log_scores

METHODS = ("last", "pool", "window", "learned")
PAIRS = {"forward": (SOURCE, TARGET), "reverse": (TARGET, SOURCE)}


def timed(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start)


def aligned(method, x, ss, ts, theta=None):
    if method in ("last", "pool"):
        return align_matrix(ss, ts, method, x.device) @ x
    if method == "learned" and theta is None:
        raise ValueError("The learned gate requires its fitted parameters")
    return soft_rows(x, ss, ts, theta if method == "learned" else None)


def adapter_features(method, x, ss, ts, adapter):
    features = aligned(method, x, ss, ts, adapter["theta"])
    if "lexical_mode" in adapter:
        from direct.lexical import append_lexical

        return append_lexical(
            features, x, ss, ts, adapter["lexical_mode"], adapter["lexical_scale"]
        )
    return features


class ModelPair:
    def __init__(self, direction):
        self.src_name, self.dst_name = PAIRS[direction]
        self.src, self.st = load_model(self.src_name, device="cuda")
        self.dst, self.tt = load_model(self.dst_name, device="cuda")
        self.sh = self.st.encode(
            prompts.chat_layout(self.st, "system").header, add_special_tokens=False
        )
        self.th = self.tt.encode(
            prompts.chat_layout(self.tt, "system").header, add_special_tokens=False
        )
        self.head = cache_tensor(self.dst, self.th)
        n = len(self.dst.layers)
        layers = [round(i * (len(self.src.layers) - 1) / (n - 1)) for i in range(n)]
        self.streams = torch.tensor(
            [2 * j + t for j in layers for t in (0, 1)], device=self.dst.device
        )

    def capture(self, text):
        ss, x, _ = block(self.src, self.st, self.sh, text)
        return ss, x[self.streams]

    def receiver_spans(self, text):
        offsets = self.tt(text, add_special_tokens=False, return_offsets_mapping=True)[
            "offset_mapping"
        ]
        return byte_spans(text, offsets)

    def map_cache(self, capture, ts, method, adapter):
        ss, x = capture
        features = adapter_features(method, x, ss, ts, adapter)
        w, b = adapter["maps"][method]
        y = features @ w + b
        layers, _, hlen, heads, width = self.head.shape
        y = y.reshape(layers, 2, len(ts), heads, width)
        y[:, 0] = rope(self.dst, y[:, 0], hlen, False)
        return torch.cat([self.head, y.to(self.head.dtype)], dim=2)

    def generate(self, prefix, q):
        return answer_batch(self.dst, self.tt, prefix, None, [q])[0]["text"]


def train_adapter(pair, docs):
    stats = {}
    bank = []
    for i, doc in enumerate(docs):
        gpu_idle_for_us()
        ss, x = pair.capture(doc)
        ts, y, _ = block(pair.dst, pair.tt, pair.th, doc)
        bank.append(
            (
                ss,
                x.to(device="cpu", dtype=torch.bfloat16),
                ts,
                y.to(device="cpu", dtype=torch.bfloat16),
            )
        )
        for method in METHODS[:-1]:
            if method not in stats:
                stats[method] = Ridge(x.shape[0], x.shape[2], y.shape[2], x.device)
            # All projections use the same stored precision, including the learned refit.
            xb = x.to(torch.bfloat16).float()
            yb = y.to(torch.bfloat16).float()
            stats[method].add(aligned(method, xb, ss, ts), yb)
        if (i + 1) % 32 == 0:
            print("Calibration documents", i + 1, flush=True)
    maps = {m: s.solve() for m, s in stats.items()}
    del stats
    targets = []
    for ss, xc, ts, yc in bank:
        gpu_idle_for_us()
        x, y = xc.to("cuda", torch.float32), yc.to("cuda", torch.float32)
        targets.append(observations(x, y, ss, ts, maps["window"]))
    with torch.enable_grad():
        theta = fit_gate(targets, x.device)
    del targets
    s = Ridge(x.shape[0], x.shape[2], y.shape[2], x.device)
    for ss, xc, ts, yc in bank:
        gpu_idle_for_us()
        x, y = xc.to("cuda", torch.float32), yc.to("cuda", torch.float32)
        s.add(aligned("learned", x, ss, ts, theta), y)
    maps["learned"] = s.solve()
    return {"theta": theta, "maps": maps, "source": pair.src_name, "target": pair.dst_name}


def run_case(pair, adapter, row):
    q = prompts.render_question(
        pair.tt,
        row["question"],
        metric="free",
        model=pair.dst_name,
        max_tokens=32,
        sampling={"temperature": 0.0},
    )
    ids = pair.th + pair.tt.encode(row["document"], add_special_tokens=False)
    capture, source_ms = timed(lambda: pair.capture(row["document"]))
    ts = pair.receiver_spans(row["document"])
    rec = dict(row, source_rows=len(capture[0]), target_rows=len(ts), source_capture_ms=source_ms)
    batch = [q]
    if row["domain"] == "identifier":
        scoring, lengths = score_questions(pair.tt, q, [row["answer"], row["decoy"]])
        batch = [*scoring, q]
    for method in ("native", "header", *METHODS):
        gpu_idle_for_us()
        prefix = None
        map_ms = None
        if method == "header":
            prefix = pair.head
        elif method in METHODS:
            prefix, map_ms = timed(lambda: pair.map_cache(capture, ts, method, adapter))
        res = answer_batch(pair.dst, pair.tt, prefix, ids if method == "native" else None, batch)
        txt = res[-1]["text"]
        if row["domain"] == "identifier":
            value = dict(**score(txt, row["answer"]), **log_scores(res[:-1], lengths))
        else:
            value = dict(text=txt, **qa_score(txt, row["refs"]))
        if map_ms is not None:
            value["mapping_ms"] = map_ms
        rec[method] = value
    return rec


def load_adapter(path, pair):
    obj = torch.load(path, map_location=pair.dst.device, weights_only=True)
    if (obj["source"], obj["target"]) != (pair.src_name, pair.dst_name):
        raise ValueError("Adapter direction does not match the loaded models")
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=PAIRS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(1421)
    gpu_idle_for_us()
    out = args.out
    rows = out / "rows"
    rows.mkdir(parents=True, exist_ok=True)
    pair = ModelPair(args.direction)
    docs, cases = study_data(pair.st, pair.tt)
    config = dict(
        version=1,
        direction=args.direction,
        revisions={k: CATALOG[k].revision for k in PAIRS[args.direction]},
        source=pair.src_name,
        target=pair.dst_name,
        squad_sha256=HASHES,
        calibration=len(docs),
        identifiers_seed=2027,
        calibration_seed=1409,
        gate_seed=1421,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        methods=list(METHODS),
    )
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Run configuration mismatch")
    write_json(config_path, config)
    path = out / "adapter.pt"
    if path.exists():
        adapter = load_adapter(path, pair)
    else:
        adapter = train_adapter(pair, docs)
        torch.save(adapter, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
    for row in cases:
        p = rows / (row["case"] + ".json")
        if p.exists():
            continue
        gpu_idle_for_us()
        rec = run_case(pair, adapter, row)
        write_json(p, rec)
        print("Scored", row["domain"], row["case"], flush=True)
    expected = {r["case"] for r in cases}
    if {p.stem for p in rows.glob("*.json")} != expected:
        raise ValueError("Incomplete or unexpected run rows")
    print("COMPLETE", args.direction, flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
