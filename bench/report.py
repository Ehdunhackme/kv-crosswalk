"""Recompute the benchmark figures' source data from individual observed outputs."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean, median
from bench.scoring import score

TASKS = ("boolq", "hotpot", "quality", "qasper")
NAMES = {"boolq": "BoolQ", "hotpot": "HotpotQA", "quality": "QuALITY", "qasper": "LongBench Qasper"}
ARMS = ("empty", "source", "transfer", "target")
LENGTHS = (256, 512, 1024, 2048, 4096)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def quant(x, p):
    x = sorted(x)
    pos = (len(x) - 1) * p
    lower = int(pos)
    return x[lower] + (x[min(lower + 1, len(x) - 1)] - x[lower]) * (pos - lower)


def estimates(rows, group):
    bins = defaultdict(list)
    for r in rows:
        bins[r[group]].append(r)
    units = [bins[k] for k in sorted(bins)]
    metrics = list(ARMS) + ["transfer_minus_target", "transfer_minus_source"]
    totals = []
    for part in units:
        sums = [math.fsum(r[a]["score"] for r in part) for a in ARMS]
        totals.append((len(part), *sums, sums[2] - sums[3], sums[2] - sums[1]))
    rng = random.Random(61103)
    draws = [[] for _ in metrics]
    for _ in range(3000):
        res = list(map(math.fsum, zip(*rng.choices(totals, k=len(totals)))))
        for j in range(len(metrics)):
            draws[j].append(100 * res[j + 1] / res[0])
    combined = list(map(math.fsum, zip(*totals)))
    result = {
        key: dict(
            score=100 * combined[j + 1] / combined[0],
            lo=quant(draws[j], 0.025),
            hi=quant(draws[j], 0.975),
        )
        for j, key in enumerate(metrics)
    }
    result.update(
        n=len(rows),
        documents=len(units),
        median_tokens=median(r["target_tokens"] for r in rows),
        range_tokens=[min(r["target_tokens"] for r in rows), max(r["target_tokens"] for r in rows)],
    )
    return result


def summarize(rows, timing, selection):
    tasks = defaultdict(list)
    assert len({(r["task"], r["case"]) for r in rows}) == len(rows)
    for r in rows:
        assert 0 < r["target_tokens"] <= 4096
        for a in ARMS:
            assert r[a]["score"] == score(r["task"], r[a]["text"], r["refs"])
        tasks[r["task"]].append(r)
    assert set(tasks) == set(TASKS) | {"sweep"}
    summary = {"tasks": {}, "sweep": {}, "timing": {}}
    for t in TASKS:
        result = estimates(tasks[t], "docid")
        assert (
            result["n"] == selection["selection"][t]["selected"]
            and result["documents"] == selection["selection"][t]["selected_documents"]
        )
        summary["tasks"][t] = result
    sets = []
    timed_sets = []
    assert len(timing) == 80 and len(tasks["sweep"]) == 240
    for n in LENGTHS:
        rr = [r for r in tasks["sweep"] if r["nominal"] == n]
        assert len(rr) == 48 and len({r["base_id"] for r in rr}) == 48
        assert Counter(r["refs"][0] for r in rr) == {"yes": 24, "no": 24}
        assert Counter(r["position"] for r in rr) == {"early": 16, "middle": 16, "late": 16}
        assert all(n - 16 <= r["target_tokens"] <= n for r in rr)
        sets.append({(r["base_id"], tuple(r["refs"]), r["position"]) for r in rr})
        summary["sweep"][str(n)] = estimates(rr, "base_id")
        tt = [r for r in timing if r["nominal"] == n]
        assert len(tt) == 16 and len({r["case"] for r in tt}) == 16
        assert {r["case"] for r in tt} <= {r["case"] for r in rr}
        timed_sets.append({r["case"].rsplit("-", 1)[0] for r in tt})
        stats = {}
        for a in ("source", "transfer", "target"):
            durations = [r[a]["ms"] for r in tt]
            assert all(math.isfinite(v) and v > 0 for v in durations)
            for r in tt:
                assert sorted(r["order"]) == ["source", "target", "transfer"]
                assert abs(r[a]["sender_ms"] + r[a]["receiver_ms"] - r[a]["ms"]) < 0.0001
            stats[a] = dict(
                p50=median(durations), q1=quant(durations, 0.25), q3=quant(durations, 0.75)
            )
        stats.update(
            n=len(tt),
            median_native_over_mapped=median(r["target"]["ms"] / r["transfer"]["ms"] for r in tt),
            mean_sender_ms=mean(r["transfer"]["sender_ms"] for r in tt),
            mean_receiver_ms=mean(r["transfer"]["receiver_ms"] for r in tt),
        )
        summary["timing"][str(n)] = stats
    assert all(s == sets[0] for s in sets) and all(s == timed_sets[0] for s in timed_sets)
    assert not {r["base_id"] for r in tasks["sweep"]} & {r["case"] for r in tasks["boolq"]}
    pairs = defaultdict(dict)
    for r in tasks["sweep"]:
        pairs[r["base_id"]][r["nominal"]] = r
    changes = [
        dict(
            docid=k,
            target_tokens=4096,
            **{a: {"score": v[4096][a]["score"] - v[256][a]["score"]} for a in ARMS},
        )
        for k, v in pairs.items()
    ]
    summary["paired_length_change"] = estimates(changes, "docid")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audit", action="store_true")
    p.add_argument("--run", type=Path, default=Path("results/public-bench"))
    p.add_argument("--out", type=Path, default=Path("evidence/public-bench"))
    args = p.parse_args()
    out = args.out
    if not args.audit:
        out.mkdir(exist_ok=True, parents=True)
        for sub in ("rows", "timing", "choices", "controls"):
            records = [read(x) for x in sorted((args.run / sub).glob("*.json"))]
            (out / (sub + ".jsonl")).write_text(
                "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
            )
        (out / "config.json").write_bytes((args.run / "config.json").read_bytes())
        (out / "selection.json").write_bytes(
            Path(".cache/public-bench/selection.json").read_bytes()
        )
    cfg = read(out / "config.json")
    sel = read(out / "selection.json")
    assert (
        cfg["checkpoint"] == "d37dde5a35126f8a5dd2b72398a13c8e12f2d0f230301a5af9909ca4d8d5666e"
        and cfg["manifest"] == sel["file_sha256"]
    )
    s = summarize(lines(out / "rows.jsonl"), lines(out / "timing.jsonl"), sel)
    from bench.choice_report import choice_summaries

    s["diagnostic"] = choice_summaries(
        lines(out / "rows.jsonl"), lines(out / "choices.jsonl"), lines(out / "controls.jsonl")
    )
    path = out / "summary.json"
    if args.audit:
        assert read(path) == s
        print(
            "Verified all row scores, sample and document counts, paired intervals, length cohorts and measured latency summaries."
        )
    else:
        path.write_text(json.dumps(s, indent=2) + "\n")


if __name__ == "__main__":
    main()
