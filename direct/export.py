"""Export all direct-KV experiments to portable JSONL and summary files."""

import argparse
import json
from pathlib import Path
from direct.report import summary


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    names = {
        "exploratory": "direct-01",
        "forward": "direct-forward",
        "reverse": "direct-reverse",
        "repair-forward": "repair-forward",
        "repair-reverse": "repair-reverse",
        "recolor-forward": "recolor-forward",
        "recolor-reverse": "recolor-reverse",
        "replicate-forward": "replicate-forward",
        "replicate-reverse": "replicate-reverse",
    }
    configs = {}
    for name, dirname in names.items():
        run = args.runs / dirname
        data = [json.loads(p.read_text()) for p in sorted((run / "rows").glob("*.json"))]
        expected = (
            84
            if name.startswith("replicate-")
            else 16
            if name.startswith("repair-")
            else 32
            if name == "exploratory" or name.startswith("recolor-")
            else 52
        )
        if len(data) != expected:
            raise ValueError(f"{name} contains {len(data)}/{expected} rows")
        configs[name] = json.loads((run / "config.json").read_text())
        (args.out / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in data), encoding="utf-8"
        )
    dump(args.out / "configs.json", configs)
    dump(args.out / "summary.json", summary(args.out))
    dump(
        args.out / "native-reinsertion.json",
        json.loads((args.runs / "direct-01" / "validation.json").read_text()),
    )
    for direction in ("forward", "reverse"):
        demo = json.loads((args.runs / ("demo-" + direction) / "verified.json").read_text())
        dump(args.out / ("packet-" + direction + ".json"), demo)
        fixed = json.loads((args.runs / ("deploy-" + direction) / "verified.json").read_text())
        dump(args.out / ("packet-corrected-" + direction + ".json"), fixed)


if __name__ == "__main__":
    main()
