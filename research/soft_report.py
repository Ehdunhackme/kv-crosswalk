"""Audit the small v3 pilot and export scores without copying any source passages."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

from common import write_json
from research.checkpoint_archive import digest

ARMS = ("joint", "fixed", "soft", "adaptive")


def load(path):
    return json.loads(path.read_text())


def validate_repairs(raw):
    plan = raw["decision"]
    length = plan["stop"] - plan["start"]
    if (
        not 0 <= plan["start"] <= plan["stop"] <= raw["tokens"]
        or length > min(192, raw["tokens"] // 4)
        or (plan["stop"] and length < 32)
    ):
        raise ValueError("Invalid repair region")
    if raw["fixed_span"]:
        start, stop = raw["fixed_span"]
        if not 0 <= start < stop <= raw["tokens"] or stop - start != 128:
            raise ValueError("Invalid fixed window")
    if not plan["stop"] and raw["soft"] != raw["adaptive"]:
        raise ValueError("Skipped repair changed prediction")
    if not raw["fixed_span"] and raw["joint"] != raw["fixed"]:
        raise ValueError("Skipped fixed repair changed prediction")


def audit_case(path, row):
    from research.metrics import score_result
    from research.needle_audit import identifier_set

    raw = load(path)
    if any(raw[k] != row[k] for k in ("case", "task", "docid")):
        raise ValueError("Case mismatch")
    validate_repairs(raw)
    record = {
        k: raw[k]
        for k in (
            "case",
            "task",
            "docid",
            "tokens",
            "fixed_span",
            "decision",
            "added_ms",
            "max_layer_relative_l2",
        )
    }
    record["output_sha256"] = digest(path)
    for arm in ARMS:
        text = raw[arm]["text"]
        score = score_result(row, text) if row["task"] == "hotpot" else identifier_set(row, text)[0]
        if score != raw[arm]["score"]:
            raise ValueError("Score mismatch")
        record[arm] = dict(score=score, finish=raw[arm]["finish"])
    return record


def summarize(cases, counts):
    if Counter(r["task"] for r in cases) != Counter(counts):
        raise ValueError("Incomplete evidence")
    summary = {}
    for name in ("ids", "hotpot"):
        group = [r for r in cases if (r["task"] == "hotpot") == (name == "hotpot")]
        summary[name] = dict(
            n=len(group),
            scores={arm: mean(r[arm]["score"] for r in group) for arm in ARMS},
            limited={arm: sum(r[arm]["finish"] == "length" for r in group) for arm in ARMS},
            reasons=dict(Counter(r["decision"]["reason"] for r in group)),
            median_extra_ms=median(r["added_ms"] for r in group),
            median_repaired_tokens=median(
                r["decision"]["stop"] - r["decision"]["start"] for r in group
            ),
        )
    return summary


def audit_fit(folder, direction, cfg):
    fit = load(folder / "fit.json")
    updates = load(folder / "updates.json")
    control = load(folder / "control.json")
    training = load(folder / "config.json")
    if (
        training["arguments"]["direction"] != direction
        or training["parent"]
        != digest(folder.parents[1] / "joint-copy-768" / direction / "portable.safetensors")
        or training["training_data"] != digest(Path(".cache/research-v2/train.jsonl"))
        or fit["long_updates"] != sum(u["target_tokens"] >= 16384 for u in updates)
        or fit["max_tokens"] != max(u["target_tokens"] for u in updates)
    ):
        raise ValueError("Wrong fit or training inputs")
    sources = {**training["hashes"], "soft_control.py": control["code"]}
    for name, expected in sources.items():
        if digest(Path("research") / name) != expected:
            raise ValueError(f"Code changed for {name}")
    if (
        fit["sha256"] != cfg["weights"]
        or fit["steps"] != len(updates)
        or control["adapter"] != cfg["weights"]
        or len(control["rows"]) != 4
    ):
        raise ValueError("Wrong control run")
    return training, updates, fit, control


def audit(base, direction, rows):
    from research.soft_pilot import SIZES

    folder = base / direction
    pilot = folder / "pilot-triton"
    done, cfg = load(pilot / "complete.json"), load(pilot / "config.json")
    if (
        not done["complete"]
        or done["count"] != len(rows)
        or cfg["counts"] != SIZES
        or cfg["args"]["direction"] != direction
        or done["spec"] != digest(pilot / "config.json")
        or cfg["weights"] != digest(folder / "alignment.safetensors")
    ):
        raise ValueError("Incomplete pilot or mismatched checkpoint")
    for name, expected in cfg["code"].items():
        if digest(Path("research") / f"{name}.py") != expected:
            raise ValueError(f"Code changed for {name}")
    cases = []
    for i, (row, expected) in enumerate(zip(rows, cfg["cases"], strict=True)):
        if sha256(json.dumps(row, sort_keys=True).encode()).hexdigest() != expected:
            raise ValueError("Manifest changed")
        cases.append(audit_case(pilot / f"{i:02}.json", row))
    summary = summarize(cases, SIZES)
    training, updates, fit, control = audit_fit(folder, direction, cfg)
    return dict(
        summary=summary,
        cases=cases,
        training=training,
        updates=updates,
        fit=fit,
        control=control,
        pilot=cfg,
    )


def main():
    from research.attention_fit import ROOT
    from research.soft_pilot import fresh

    base = ROOT / "soft-v3"
    rows = list(fresh())
    data = {d: audit(base, d, rows) for d in ("forward", "reverse")}
    for direction, record in data.items():
        print(direction, record["summary"])
        for key in ("joint", "soft_torch", "soft_triton"):
            vals = [r[key] for r in record["control"]["rows"]]
            print(
                key,
                "prefix ms",
                median(r["prefix_ms"] for r in vals),
                "mean attention KL",
                mean(r["attention_kl"] for r in vals),
            )
    kernel = load(base / "kernel.json")
    shapes = {(n, norm) for n in (1, 73, 4096, 16384) for norm in (False, True)}
    if (
        len(kernel) != len(shapes)
        or {(r["tokens"], r["norm"]) for r in kernel} != shapes
        or any(not 0 <= r["relative_l2"] < 0.001 for r in kernel)
    ):
        raise ValueError("Kernel check failed")
    write_json(Path("evidence/soft-v3.json"), dict(kernel=kernel, directions=data))


if __name__ == "__main__":
    main()
