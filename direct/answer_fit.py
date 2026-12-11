"""Fit a low-rank affine cache update against frozen-receiver answer behavior."""

import argparse
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from speculative_encoding import prompts
from speculative_encoding.encode import cache_from_prefix
from speculative_encoding.serving.hf_engine import answer_batch

from challenge import render, make_one_letter_cases
from corpus import SHOPS, QUESTION, code
from common import gpu_idle_for_us, write_json
from direct.coverage import ID
from direct.data import squad, qa_score
from direct.pilot import rope
from direct.study import ModelPair, PAIRS, adapter_features


def rows_for_fit():
    rng = random.Random(50311)
    rows = []
    used = set()
    for i in range(256):
        names = list(SHOPS)
        rng.shuffle(names)
        asked = names[i % 6]
        records = {}
        for name in names:
            value = code(rng)
            while value in used:
                value = code(rng)
            used.add(value)
            records[name] = value
        if i % 2 == 0:
            other = rng.choice([n for n in names if n != asked])
            pos = rng.choice((0, 1, 2, 4, 5, 6))
            original = records[asked]
            chars = [
                c
                for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                if c != original[pos] and original[:pos] + c + original[pos + 1 :] not in used
            ]
            value = original[:pos] + rng.choice(chars) + original[pos + 1 :]
            used.add(value)
            records[other] = value
        rows.append(
            dict(
                document=render(names, records),
                question=QUESTION.replace("North", asked),
                label=records[asked],
            )
        )
    qa = squad("train", 128)
    for r in qa:
        rows.append(dict(document=r["document"], question=r["question"], label=r["refs"][0]))
    rng.shuffle(rows)
    return rows


def fresh_qa():
    earlier = squad("dev", 40)
    titles = {r["article"] for r in earlier[20:]}
    seen = {r["document"] for r in earlier}
    rng = random.Random(56813)
    # squad() above verified this exact file's SHA-256.
    articles = json.loads(Path(".cache/squad/dev-v1.1.json").read_bytes())["data"]
    selected = []
    for article in articles:
        if article["title"] not in titles:
            continue
        options = []
        for para in article["paragraphs"]:
            doc = para["context"]
            if (
                doc in seen
                or not doc.isascii()
                or not 45 <= len(doc.split()) <= 140
                or doc.strip() != doc
            ):
                continue
            for qa in para["qas"]:
                refs = list(dict.fromkeys(a["text"] for a in qa["answers"]))
                if refs and max(len(ref.split()) for ref in refs) <= 8:
                    options.append(
                        dict(
                            case=qa["id"],
                            document=doc,
                            question=qa["question"]
                            + " Reply with just the short answer from the passage.",
                            refs=refs,
                            article=article["title"],
                            domain="squad",
                            task="qa_new",
                        )
                    )
        if not options:
            raise ValueError("No unused QA paragraph in " + article["title"])
        selected.append(rng.choice(options))
    if len(selected) != 20:
        raise ValueError("Incomplete fresh QA cohort")
    return selected


def evaluation(st, tt):
    tasks = []
    used = set()
    for task, seed, n in (
        ("test", 59471, 16),
        ("replication", 61913, 16),
        ("other_depot", 72217, 8),
    ):
        cases = make_one_letter_cases(st, tt, n, seed)
        values = {v for r in cases for v in ID.findall(r["document"])}
        if used & values:
            raise ValueError("Overlapping test identifiers")
        used.update(values)
        for r in cases:
            query = QUESTION
            if task == "other_depot":
                query = QUESTION.replace("North", r["decoy_depot"])
                r = dict(r, answer=r["decoy"], decoy=r["answer"])
            tasks.append(
                dict(r, case=task + "-" + r["case"], task=task, domain="identifier", question=query)
            )
    tasks.extend(dict(r, task="qa") for r in squad("dev", 40)[20:])
    return tasks + fresh_qa()


def finish_prefix(pair, y, n):
    layers, _, h, heads, width = pair.head.shape
    kv = y.reshape(layers, 2, n, heads, width)
    payload = torch.stack((rope(pair.dst, kv[:, 0], h, False), kv[:, 1]), dim=1).to(pair.head.dtype)
    return torch.cat((pair.head, payload), dim=2)


def answer_logits(pair, cache, prefix_n, seq, question_n):
    positions = torch.arange(prefix_n, prefix_n + seq.numel(), device=seq.device)
    hidden = pair.dst.forward(seq, positions, cache)
    return pair.dst.logits(hidden[question_n - 1 :]).float()


def train(pair, base, rows, out, *, peak_lr=0.0007, end_lr=0.0002, negative_weight=0.0):
    w, b = base["maps"]["learned"]
    rank = 16
    with torch.no_grad():
        x_energy = 0
        y_energy = 0
        n_values = 0
        for row in rows[:16]:
            gpu_idle_for_us()
            ss, x = pair.capture(row["document"])
            ts = pair.receiver_spans(row["document"])
            f = adapter_features("learned", x, ss, ts, base)
            x_energy = x_energy + f.square().mean(-1).sum(-1)
            y_energy = y_energy + (f @ w + b).square().mean(-1).sum(-1)
            n_values += len(ts)
        x_scale = (x_energy / n_values).clamp_min(1e-8).rsqrt()[:, None, None]
        y_scale = (y_energy / n_values).clamp_min(1e-8).sqrt()[:, None, None]
    a = torch.nn.Parameter(
        torch.randn(w.shape[0], w.shape[1], rank, device=w.device) / math.sqrt(w.shape[1])
    )
    z = torch.nn.Parameter(torch.zeros(w.shape[0], rank, w.shape[2], device=w.device))
    opt = torch.optim.Adam([a, z], lr=peak_lr)
    progress = out / "training.pt"
    start = 0
    if progress.exists():
        saved = torch.load(progress, map_location=w.device, weights_only=True)
        with torch.no_grad():
            a.copy_(saved["a"])
            z.copy_(saved["z"])
        opt.load_state_dict(saved["opt"])
        start = saved["step"]
    history = []
    for i in range(start, len(rows)):
        gpu_idle_for_us()
        r = rows[i]
        with torch.no_grad():
            q = prompts.render_question(
                pair.tt,
                r["question"],
                metric="free",
                model=pair.dst_name,
                max_tokens=32,
                sampling={"temperature": 0.0},
            )
            target = pair.tt.encode(r["label"], add_special_tokens=False)
            if not target:
                raise ValueError("Empty training answer")
            labels = torch.tensor(target + [pair.tt.eos_token_id], device=w.device)
            seq = torch.tensor(list(q.after_ids) + target, device=w.device)
            ss, x = pair.capture(r["document"])
            ts = pair.receiver_spans(r["document"])
            feat = adapter_features("learned", x, ss, ts, base)
            initial = feat @ w + b
            native_ids = pair.th + pair.tt.encode(r["document"], add_special_tokens=False)
            native = pair.dst.native_prefix(torch.tensor(native_ids, device=w.device))
            teacher = answer_logits(pair, native, len(native_ids), seq, len(q.after_ids)).softmax(
                -1
            )
            del native, x
        rate = (
            peak_lr * (i + 1) / 16
            if i < 16
            else end_lr
            + (peak_lr - end_lr) * (1 + math.cos(math.pi * (i - 16) / (len(rows) - 17))) / 2
        )
        opt.param_groups[0]["lr"] = rate
        adjusted = initial + ((feat * x_scale) @ a @ z) * y_scale
        prefix = finish_prefix(pair, adjusted, len(ts))
        student = answer_logits(
            pair, cache_from_prefix(pair.dst, prefix), prefix.shape[2], seq, len(q.after_ids)
        )
        ce = F.cross_entropy(student, labels)
        loss = 0.75 * ce - 0.25 * (teacher * student.log_softmax(-1)).sum(-1).mean()
        if negative_weight and r.get("negatives"):
            penalties = []
            gold_tokens = target + [pair.tt.eos_token_id]
            for negative in r["negatives"]:
                other = pair.tt.encode(negative, add_special_tokens=False) + [pair.tt.eos_token_id]
                divergence = next(
                    (j for j, (g, h) in enumerate(zip(gold_tokens, other)) if g != h), None
                )
                if divergence is not None:
                    scores = student[divergence]
                    penalties.append(
                        F.softplus(1 + scores[other[divergence]] - scores[gold_tokens[divergence]])
                    )
            if penalties:
                loss = loss + negative_weight * torch.stack(penalties).mean()
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([a, z], 1.0, error_if_nonfinite=True)
        if i == 0 and (norm.item() == 0 or z.grad is None):
            raise RuntimeError("Missing adapter gradient")
        opt.step()
        history.append(float(ce.detach()))
        del prefix, student, loss, ce, adjusted
        if (i + 1) % 32 == 0:
            tmp = progress.with_suffix(".tmp")
            torch.save(dict(a=a.detach(), z=z.detach(), opt=opt.state_dict(), step=i + 1), tmp)
            tmp.replace(progress)
            print("Fit", i + 1, "mean CE", round(sum(history) / len(history), 3), flush=True)
            history.clear()
    with torch.no_grad():
        new_w = w + (x_scale * a) @ (z * y_scale)
        return dict(base, maps={"learned": (new_w, b)}, correction="keys", answer_updates=len(rows))


def score_generation(pair, ev, folder, arms, direction):
    with torch.no_grad():
        for r in ev:
            path = folder / (r["case"] + ".json")
            if path.exists():
                continue
            gpu_idle_for_us()
            captured = pair.capture(r["document"])
            ts = pair.receiver_spans(r["document"])
            q = prompts.render_question(
                pair.tt,
                r["question"],
                model=pair.dst_name,
                metric="free",
                max_tokens=32,
                sampling={"temperature": 0.0},
            )
            rec = dict(r)
            for arm, fit in arms:
                gpu_idle_for_us()
                prefix = None if fit is None else pair.map_cache(captured, ts, "learned", fit)
                ids = (
                    pair.th + pair.tt.encode(r["document"], add_special_tokens=False)
                    if fit is None
                    else None
                )
                text = answer_batch(pair.dst, pair.tt, prefix, ids, [q])[0]["text"]
                if r["domain"] == "identifier":
                    hit = ID.search(text)
                    rec[arm] = dict(
                        text=text,
                        strict=text.strip() == r["answer"],
                        first=bool(hit and hit.group() == r["answer"]),
                    )
                else:
                    rec[arm] = dict(text=text, **qa_score(text, r["refs"]))
            write_json(path, rec)
            print("Scored", direction, r["case"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", required=True, choices=PAIRS)
    p.add_argument("--source-fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(50311)
    gpu_idle_for_us()
    pair = ModelPair(args.direction)
    assert not any(
        p.requires_grad for model in (pair.src.model, pair.dst.model) for p in model.parameters()
    )
    base = torch.load(args.source_fit, map_location="cuda", weights_only=True)["keys"]
    assert (base["source"], base["target"]) == (pair.src_name, pair.dst_name)
    rows = rows_for_fit()
    ev = evaluation(pair.st, pair.tt)
    train_ids = {v for r in rows for v in ID.findall(r["document"])}
    assert not train_ids & {v for r in ev for v in ID.findall(r["document"])}
    assert not {r["document"] for r in rows} & {r["document"] for r in ev}
    cfg = dict(
        version=1,
        source=pair.src_name,
        target=pair.dst_name,
        training_examples=len(rows),
        seed=50311,
        rank=16,
        trained_scalars=sum(
            16 * (w.shape[1] + w.shape[2]) * w.shape[0] for w, b in base["maps"].values()
        ),
    )
    out = args.out
    folder = out / "rows"
    folder.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != cfg:
        raise ValueError("Run configuration mismatch")
    write_json(out / "config.json", cfg)
    ckpt = out / "adapter.pt"
    if ckpt.exists():
        tuned = torch.load(ckpt, map_location="cuda", weights_only=True)
    else:
        tuned = train(pair, base, rows, out)
        tmp = ckpt.with_suffix(".tmp")
        torch.save(tuned, tmp)
        tmp.replace(ckpt)
    score_generation(
        pair, ev, folder, (("native", None), ("shipped", base), ("tuned", tuned)), args.direction
    )
    print("COMPLETE", args.direction, flush=True)


if __name__ == "__main__":
    main()
