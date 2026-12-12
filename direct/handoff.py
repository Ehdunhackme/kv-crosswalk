"""Export a fitted adapter, map a document on the sender and decode on a separate receiver."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from speculative_encoding import prompts
from speculative_encoding.models import CATALOG, load_model, load_tokenizer
from speculative_encoding.serving.hf_engine import answer_batch

from common import gpu_idle_for_us
from direct.alignment import byte_spans
from direct.pilot import block
from direct.study import METHODS, PAIRS, ModelPair, aligned, load_adapter

LIMIT = 4096


def save_packet(path, tensors, metadata):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(tmp), metadata=metadata
    )
    tmp.replace(path)


def read_packet(path, kind):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        if meta.get("format") != kind:
            raise ValueError("Unexpected file format")
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    return meta, tensors


def export(args):
    pair = ModelPair(args.direction)
    if args.correction:
        all_fits = torch.load(args.fit, map_location=pair.dst.device, weights_only=True)
        fit = all_fits[args.correction]
        if (fit["source"], fit["target"]) != (
            pair.src_name,
            pair.dst_name,
        ) or args.method != "learned":
            raise ValueError("Correction requires its fitted direction and learned gate")
    else:
        fit = load_adapter(args.fit, pair)
    w, b = fit["maps"][args.method]
    positions = torch.arange(LIMIT + len(pair.th), device="cuda")[None]
    cos, sin = pair.dst.decoder.rotary_emb(pair.head, positions)
    tensors = {
        "w": w,
        "b": b,
        "header": pair.head,
        "streams": pair.streams,
        "cos": cos[0, len(pair.th) :],
        "sin": sin[0, len(pair.th) :],
        "theta": fit["theta"],
    }
    meta = {
        "format": "kv-crosswalk-adapter-v1",
        "source": pair.src_name,
        "target": pair.dst_name,
        "method": args.method,
        "correction": args.correction or fit.get("correction", "none"),
        "source_revision": CATALOG[pair.src_name].revision,
        "target_revision": CATALOG[pair.dst_name].revision,
    }
    if "answer_updates" in fit:
        meta["answer_updates"] = str(fit["answer_updates"])
    if "lexical_mode" in fit:
        meta["lexical_mode"] = fit["lexical_mode"]
        tensors["lexical_scale"] = fit["lexical_scale"]
    save_packet(args.out, tensors, meta)
    print(args.out, flush=True)


def map_packet(meta, tensors, src, st, tt, text):
    if (
        CATALOG[meta["source"]].revision != meta["source_revision"]
        or CATALOG[meta["target"]].revision != meta["target_revision"]
    ):
        raise ValueError("Model revisions differ from adapter")
    ts = byte_spans(
        text, tt(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    )
    if not ts or len(ts) > len(tensors["cos"]):
        raise ValueError(f"Expected 1 to {len(tensors['cos'])} receiver document tokens")
    sh = st.encode(prompts.chat_layout(st, "system").header, add_special_tokens=False)
    ss, x, _ = block(src, st, sh, text)
    x = x[tensors["streams"].to(x.device)]
    features = aligned(meta["method"], x, ss, ts, tensors["theta"].to(x.device))
    if "lexical_mode" in meta:
        from direct.lexical import append_lexical

        features = append_lexical(
            features, x, ss, ts, meta["lexical_mode"], tensors["lexical_scale"].to(x.device)
        )
    y = features @ tensors["w"].to(x.device) + tensors["b"].to(x.device)
    head = tensors["header"].to(x.device)
    layers, _, _, heads, width = head.shape
    y = y.reshape(layers, 2, len(ts), heads, width)
    k = y[:, 0]
    a, b = k.chunk(2, dim=-1)
    cos, sin = [
        tensors[name][: len(ts)].to(x.device, torch.float32)[None, :, None, :]
        for name in ("cos", "sin")
    ]
    y[:, 0] = k * cos + torch.cat([-b, a], dim=-1) * sin
    return torch.cat([head, y.to(head.dtype)], dim=2)


def pack(args):
    meta, tensors = read_packet(args.adapter, "kv-crosswalk-adapter-v1")
    text = args.document.read_text(encoding="utf-8")
    src, st = load_model(meta["source"], device="cuda", check=False)
    tt = load_tokenizer(meta["target"])
    prefix = map_packet(meta, tensors, src, st, tt, text)
    info = {
        "format": "kv-crosswalk-cache-v1",
        "target": meta["target"],
        "target_revision": meta["target_revision"],
    }
    save_packet(args.out, {"kv": prefix}, info)
    print(
        json.dumps(
            {
                "prefix_tokens": prefix.shape[2],
                "payload_bytes": prefix.numel() * prefix.element_size(),
            }
        )
    )


def answer(args):
    meta, tensors = read_packet(args.cache, "kv-crosswalk-cache-v1")
    if set(tensors) != {"kv"} or CATALOG[meta["target"]].revision != meta["target_revision"]:
        raise ValueError("Unexpected tensor set or receiver revision")
    dst, tt = load_model(meta["target"], device="cuda", check=False)
    q = prompts.render_question(
        tt,
        args.question,
        metric="free",
        model=meta["target"],
        max_tokens=args.max_tokens,
        sampling={"temperature": 0.0},
    )
    lengths = []

    def record(module, params, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None:
            raise ValueError("Unexpected receiver input")
        lengths.append(ids.shape[-1])

    hook = dst.decoder.register_forward_pre_hook(record, with_kwargs=True)
    try:
        out = answer_batch(dst, tt, tensors["kv"], None, [q])[0]["text"]
    finally:
        hook.remove()
    if not lengths or lengths[0] != len(q.after_ids) or any(n != 1 for n in lengths[1:]):
        raise ValueError(f"Unexpected receiver trace: {lengths}")
    report = dict(
        target=meta["target"],
        text=out,
        prefix_tokens=tensors["kv"].shape[2],
        question_tokens=len(q.after_ids),
        receiver_forward_lengths=lengths,
        packet_tensors=sorted(tensors),
    )
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("export")
    p.add_argument("--direction", choices=PAIRS, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--method", choices=METHODS, default="learned")
    p.add_argument("--correction", choices=["keys", "values"])
    p.add_argument("--out", type=Path, required=True)
    p = subs.add_parser("pack")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--document", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = subs.add_parser("answer")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--json", type=Path)
    args = parser.parse_args()
    gpu_idle_for_us()
    {"export": export, "pack": pack, "answer": answer}[args.command](args)


if __name__ == "__main__":
    with torch.no_grad():
        main()
