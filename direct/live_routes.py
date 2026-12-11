"""Run the fixed native-on-miss rule on prompt-only inputs with the released adapter."""

import argparse
import json
from pathlib import Path

import torch
from speculative_encoding import prompts
from speculative_encoding.models import load_model
from speculative_encoding.serving.hf_engine import answer_batch

from common import gpu_idle_for_us, write_json
from direct.handoff import map_packet, read_packet
from direct.id_guard import check_identifier


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    gpu_idle_for_us()
    meta, weights = read_packet(args.adapter, "kv-crosswalk-adapter-v1")
    assert meta.get("preceding_updates") == "1280" and meta["answer_updates"] == "1024"
    source, st = load_model(meta["source"], device="cuda", check=False)
    target, tt = load_model(meta["target"], device="cuda", check=False)
    weights = {k: v.to(source.device) for k, v in weights.items()}
    header = tt.encode(prompts.chat_layout(tt, "system").header, add_special_tokens=False)
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = [json.loads(line) for line in args.prompts.read_text().splitlines()]
    if len(inputs) != 288 or len({row["case"] for row in inputs}) != 288:
        raise ValueError("Expected all 288 unique ID prompts")
    for row in inputs:
        if set(row) != {"case", "document", "question"}:
            raise ValueError("The live run only accepts prompt fields")
        dst = args.out / (row["case"] + ".json")
        if dst.exists():
            continue
        gpu_idle_for_us()
        doc = row["document"]
        q = prompts.render_question(
            tt,
            row["question"],
            model=meta["target"],
            metric="free",
            max_tokens=32,
            sampling={"temperature": 0.0},
        )
        prefix = map_packet(meta, weights, source, st, tt, doc)
        raw = answer_batch(target, tt, prefix, None, [q])[0]["text"]
        status, _ = check_identifier(doc, raw)
        final, native_tokens = raw, 0
        if status != "present":
            gpu_idle_for_us()
            ids = header + tt.encode(doc, add_special_tokens=False)
            final = answer_batch(target, tt, None, ids, [q])[0]["text"]
            native_tokens = len(ids)
        write_json(
            dst, dict(case=row["case"], raw=raw, text=final, native_prefix_tokens=native_tokens)
        )
    print("COMPLETE live routes", flush=True)


if __name__ == "__main__":
    main()
