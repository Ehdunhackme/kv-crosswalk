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


def summarize_soft():
    data = read(ROOT / "evidence" / "soft-v3.json")
    print("\nExperimental alignment pilot (separate questions)")
    for direction, run in data["directions"].items():
        ids = [c for c in run["cases"] if c["task"].startswith("ruler_niah_")]
        qa = [c for c in run["cases"] if c["task"] == "hotpot"]
        controls = run["control"]["rows"]
        if (len(ids), len(qa), len(controls)) != (8, 6, 4):
            raise ValueError(f"Incomplete pilot for {direction}")
        print(direction)
        for arm, label in (("joint", "Joint"), ("fixed", "Joint + 128"),
                           ("soft", "Soft"), ("adaptive", "Soft + adaptive")):
            hits = sum(c[arm]["score"] for c in ids)
            f1 = 100 * mean(c[arm]["score"] for c in qa)
            print(f"  {label:16} {hits:.0f}/{len(ids)} IDs   {f1:.1f} HotpotQA F1")
        for arm in ("joint", "soft_torch", "soft_triton"):
            ms = median(r[arm]["prefix_ms"] for r in controls)
            kl = mean(r[arm]["attention_kl"] for r in controls)
            print(f"  {arm:16} {ms:6.1f} ms to prefix before repair   {kl:.3f} attention KL")


if __name__ == "__main__":
    for direction in ("forward", "reverse"):
        summarize(direction)
    summarize_soft()
