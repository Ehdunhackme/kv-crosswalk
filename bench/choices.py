import argparse
import json
from pathlib import Path
import torch
from speculative_encoding import prompts
from speculative_encoding.serving.hf_engine import build_cache
from bench.run import Bench, ROOT
from common import gpu_idle_for_us, write_json
from direct.handoff import map_packet


def ranked(bench, r, arm):
    if arm == "source":
        m, tok, header, name = bench.src, bench.st, bench.sh, bench.meta["source"]
    else:
        m, tok, header, name = bench.dst, bench.tt, bench.th, bench.meta["target"]
    q = prompts.render_question(
        tok, r["question"], model=name, metric="free", max_tokens=32, sampling={"temperature": 0.0}
    )
    if arm == "transfer":
        prefix = map_packet(bench.meta, bench.weights, bench.src, bench.st, bench.tt, r["doc"])
        cache, n = build_cache(m, prefix, None)
    else:
        ids = header if arm == "empty" else header + tok.encode(r["doc"], add_special_tokens=False)
        cache, n = build_cache(m, None, ids)
    seq = torch.tensor(list(q.after_ids), device=m.device)
    h = m.forward(seq, torch.arange(n, n + len(seq), device=m.device), cache)
    probs = m.logits(h[-1:]).float().softmax(-1)[0]
    choices = list("ABCD") if r["task"] == "quality" else ["Yes", "No"]
    masses = {}
    for c in choices:
        variants = [tok.encode(v, add_special_tokens=False) for v in (c, c.lower())]
        assert all(len(v) == 1 for v in variants)
        masses[c.lower()] = float(probs[[v[0] for v in variants]].sum().item())
    return dict(label=max(masses, key=masses.get), mass=masses)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--adapter", type=Path, default=Path("results/contrast-forward/near-miss.safetensors")
    )
    p.add_argument("--out", type=Path, default=Path("results/public-bench/choices"))
    args = p.parse_args()
    gpu_idle_for_us()
    bench = Bench(args.adapter)
    args.out.mkdir(exist_ok=True, parents=True)
    rows = [json.loads(l) for l in (ROOT / "manifest.jsonl").read_text().splitlines()]
    for r in rows:
        if r["task"] not in ("boolq", "quality"):
            continue
        dest = args.out / (r["task"] + "-" + r["case"] + ".json")
        if dest.exists():
            continue
        out = {k: r[k] for k in ("case", "docid", "task", "refs")}
        for a in ("empty", "source", "transfer", "target"):
            gpu_idle_for_us()
            out[a] = ranked(bench, r, a)
        write_json(dest, out)
    print("COMPLETE label ranking", flush=True)


if __name__ == "__main__":
    main()
