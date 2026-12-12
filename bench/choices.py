import argparse
import json
from pathlib import Path
import torch
from speculative_encoding import prompts
from speculative_encoding.serving.hf_engine import build_cache
from bench.run import Bench, ROOT, stable
from common import gpu_idle_for_us, write_json
from direct.handoff import map_packet
from direct.pilot import cache_tensor
from speculative_encoding.serving.hf_engine import answer_batch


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


def control(bench, rows, folder):
    folder.mkdir(exist_ok=True)
    for label in ("boolq", "hotpot", "qasper", "quality", 256, 512, 1024, 2048, 4096):
        batch = sorted(
            (r for r in rows if r.get("nominal", r["task"]) == label),
            key=lambda r: stable("sanity/" + r["case"]),
        )
        for r in batch[: (6 if isinstance(label, int) else 2)]:
            path = folder / (r["task"] + "-" + r["case"] + ".json")
            if path.exists():
                continue
            gpu_idle_for_us()
            ids = bench.th + bench.tt.encode(r["doc"], add_special_tokens=False)
            q = prompts.render_question(
                bench.tt,
                r["question"],
                model=bench.meta["target"],
                metric="free",
                max_tokens=32,
                sampling={"temperature": 0.0},
            )
            direct = answer_batch(bench.dst, bench.tt, None, ids, [q])[0]["text"]
            tensor = cache_tensor(bench.dst, ids)
            restored = answer_batch(bench.dst, bench.tt, tensor, None, [q])[0]["text"]
            write_json(
                path,
                dict(
                    task=r["task"],
                    case=r["case"],
                    target_tokens=r["target_tokens"],
                    native=direct,
                    imported=restored,
                    equal=restored == direct,
                ),
            )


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
    rows = [json.loads(line) for line in (ROOT / "manifest.jsonl").read_text().splitlines()]
    for r in rows:
        if r["task"] not in ("boolq", "quality", "sweep"):
            continue
        dest = args.out / (r["task"] + "-" + r["case"] + ".json")
        if dest.exists():
            continue
        out = {k: r[k] for k in ("case", "docid", "task", "refs")}
        for a in ("empty", "source", "transfer", "target"):
            gpu_idle_for_us()
            out[a] = ranked(bench, r, a)
        write_json(dest, out)
    control(bench, rows, args.out.parent / "controls")
    print("COMPLETE label ranking", flush=True)


if __name__ == "__main__":
    main()
