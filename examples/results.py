"""Summarize the published scores and timing trials without loading a model."""

import json
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures" / "research-v2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(direction):
    cases = read(FIGURES / "quick-anchor.json")["directions"][direction]["cases"]
    lookups = [r for r in cases if r["task"].startswith("ruler_niah_")]
    qa = [r for r in cases if r["task"] == "hotpot"]
    tasks = read(FIGURES / "paired-repair.json")[direction]["tasks"]
    uuids = [r["joint"]["exact"] for name, r in tasks.items()
             if name.startswith(("ruler_niah_single_3_", "ruler_niah_multikey_3_"))]
    timings = read(ROOT / "evidence" / "segmented-timing" / f"{direction}.json")
    trials = [r["arms"] for r in timings if r["length"] == 16384]
    total = sum(r["n"] for r in uuids)
    if (len(lookups), len(qa), total, len(trials)) != (16, 8, 64, 16):
        raise ValueError(f"Incomplete results for {direction}")

    print(direction)
    for key, name in (("joint", "Map only"), ("refresh", "Local repair")):
        hits = sum(r[key] for r in lookups)
        f1 = mean(r[key] for r in qa) * 100
        print(f"  {name:14} {hits:2.0f}/{len(lookups)} IDs   {f1:.1f} HotpotQA F1")
    correct = sum(round(r["score"] * r["n"] / 100) for r in uuids)
    squad = tasks["squad-development"]["joint"]["overall"]["score"]
    print(f"  Fixed repair   {correct}/{total} UUIDs {squad:.1f} SQuAD F1")
    native = median(r["target"]["total_ms"] for r in trials)
    full = median(r["transfer"]["total_ms"] for r in trials)
    cached = median(r["transfer"]["handoff_ms"] for r in trials)
    print(f"  16k median ms  {native:.0f} native, {full:.0f} full ({native/full:.2f}x), "
          f"{cached:.0f} cached ({native/cached:.2f}x)")


if __name__ == "__main__":
    for direction in ("forward", "reverse"):
        summarize(direction)
