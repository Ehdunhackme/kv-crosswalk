import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter
import platform
import subprocess
import torch
import transformers
from speculative_encoding import prompts
from speculative_encoding.models import CATALOG, load_model
from speculative_encoding.serving.hf_engine import answer_batch, build_cache
from common import gpu_idle_for_us, write_json
from direct.handoff import map_packet, read_packet
from bench.scoring import score

ROOT = Path(".cache/public-bench")
EXPECTED = "d37dde5a35126f8a5dd2b72398a13c8e12f2d0f230301a5af9909ca4d8d5666e"


def stable(s):
    return sha256(s.encode()).hexdigest()


class Bench:
    def __init__(self, path):
        if sha256(path.read_bytes()).hexdigest() != EXPECTED:
            raise ValueError("Expected the frozen forward near-miss checkpoint")
        self.meta, weights = read_packet(path, "kv-crosswalk-adapter-v1")
        self.src, self.st = load_model(self.meta["source"], device="cuda", check=False)
        self.dst, self.tt = load_model(self.meta["target"], device="cuda", check=False)
        self.weights = {k: v.to(self.src.device) for k, v in weights.items()}
        self.sh = self.st.encode(
            prompts.chat_layout(self.st, "system").header, add_special_tokens=False
        )
        self.th = self.tt.encode(
            prompts.chat_layout(self.tt, "system").header, add_special_tokens=False
        )
        self.empty = {}

    def generate(self, r, arm):
        source = arm == "source"
        model, tok, name, header = (
            (self.src, self.st, self.meta["source"], self.sh)
            if source
            else (self.dst, self.tt, self.meta["target"], self.th)
        )
        q = prompts.render_question(
            tok,
            r["question"],
            model=name,
            metric="free",
            max_tokens=32,
            sampling={"temperature": 0.0},
        )
        prefix, ids = None, None
        if arm == "transfer":
            prefix = map_packet(self.meta, self.weights, self.src, self.st, self.tt, r["doc"])
        elif arm == "empty":
            if r["question"] in self.empty:
                return self.empty[r["question"]]
            ids = header
        else:
            ids = header + tok.encode(r["doc"], add_special_tokens=False)
        answer = answer_batch(model, tok, prefix, ids, [q])[0]["text"]
        if arm == "empty":
            self.empty[r["question"]] = answer
        return answer

    def first_token(self, row, arm):
        model, tok, name, header = (
            (self.src, self.st, self.meta["source"], self.sh)
            if arm == "source"
            else (self.dst, self.tt, self.meta["target"], self.th)
        )
        torch.cuda.synchronize()
        start = perf_counter()
        q = prompts.render_question(
            tok,
            row["question"],
            model=name,
            metric="free",
            max_tokens=1,
            sampling={"temperature": 0.0},
        )
        sender = 0.0
        if arm == "transfer":
            prefix = map_packet(self.meta, self.weights, self.src, self.st, self.tt, row["doc"])
            torch.cuda.synchronize()
            sender = 1000 * (perf_counter() - start)
            cache, n = build_cache(model, prefix, None)
            seq = list(q.after_ids)
        else:
            seq = header + tok.encode(row["doc"], add_special_tokens=False) + list(q.after_ids)
            cache = model.new_cache()
            n = 0
        ids = torch.tensor(seq, device=model.device)
        hidden = model.forward(ids, torch.arange(n, n + len(seq), device=model.device), cache)
        token = int(model.logits(hidden[-1:]).argmax(-1).item())
        torch.cuda.synchronize()
        total = 1000 * (perf_counter() - start)
        return dict(ms=total, sender_ms=sender, receiver_ms=total - sender, token=token)


def manage_timing(bench, items, out):
    folder = out / "timing"
    folder.mkdir(exist_ok=True)
    for length in (256, 512, 1024, 2048, 4096):
        cohort = sorted(
            [r for r in items if r.get("nominal") == length],
            key=lambda r: stable("timing/" + r["base_id"]),
        )
        for i, r in enumerate(cohort[:18]):
            warm = i < 2
            path = folder / f"{length}-{i:02}.json"
            if path.exists() and not warm:
                continue
            arms = ["source", "transfer", "target"]
            random.Random(12211 + i + length).shuffle(arms)
            result = {}
            for arm in arms:
                gpu_idle_for_us()
                result[arm] = bench.first_token(r, arm)
            if not warm:
                write_json(
                    path,
                    dict(
                        case=r["case"],
                        nominal=length,
                        target_tokens=r["target_tokens"],
                        source_tokens=r["source_tokens"],
                        order=arms,
                        **result,
                    ),
                )
        print("TTFT complete", length, flush=True)


def manage_quality(bench, items, out):
    folder = out / "rows"
    folder.mkdir(exist_ok=True)
    order = sorted(items, key=lambda r: stable("run/" + r["task"] + "/" + r["case"]))
    for i, r in enumerate(order):
        path = folder / (r["task"] + "-" + r["case"] + ".json")
        if path.exists():
            continue
        row = {k: v for k, v in r.items() if k not in ("doc", "question")}
        arms = ["empty", "source", "transfer", "target"]
        for arm in arms:
            gpu_idle_for_us()
            answer = bench.generate(r, arm)
            row[arm] = dict(text=answer, score=score(r["task"], answer, r["refs"]))
        write_json(path, row)
        if (i + 1) % 25 == 0:
            print("Scored", i + 1, "of", len(items), flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--adapter", type=Path, default=Path("results/contrast-forward/near-miss.safetensors")
    )
    p.add_argument("--out", type=Path, default=Path("results/public-bench"))
    args = p.parse_args()
    gpu_idle_for_us()
    manifest = ROOT / "manifest.jsonl"
    selection = json.loads((ROOT / "selection.json").read_text())
    assert sha256(manifest.read_bytes()).hexdigest() == selection["file_sha256"]
    items = [json.loads(line) for line in manifest.read_text().splitlines()]
    if len({(r["case"], r["task"]) for r in items}) != len(items):
        raise ValueError("Duplicate case")
    bench = Bench(args.adapter)
    args.out.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        checkpoint=EXPECTED,
        source_revision=CATALOG[bench.meta["source"]].revision,
        target_revision=CATALOG[bench.meta["target"]].revision,
        manifest=selection["file_sha256"],
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        python=platform.python_version(),
        cuda=torch.version.cuda,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        deterministic_greedy=True,
    )
    path = args.out / "config.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("Configuration changed across resume")
    write_json(path, cfg)
    manage_timing(bench, items, args.out)
    manage_quality(bench, items, args.out)
    print("COMPLETE public suite", flush=True)


if __name__ == "__main__":
    main()
