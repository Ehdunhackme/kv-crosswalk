"""Run a sender and receiver in fresh processes and audit the serialized prefix."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from corpus import QUESTION


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", required=True, choices=("forward", "reverse"))
    p.add_argument("--fit-dir", type=Path, required=True)
    p.add_argument("--corrected", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--adapter", type=Path, help="Audit an already exported adapter")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = sorted(args.fit_dir.joinpath("rows").glob("*.json"))
    first = next((f for f in cases if "answer" in json.loads(f.read_text())), None)
    if first is None:
        raise ValueError("Need completed identifier cases")
    row = json.loads(first.read_text())
    fit = args.fit_dir / ("corrections.pt" if args.corrected else "adapter.pt")
    extra = ["--correction", "keys"] if args.corrected else []
    path = args.out / ("key-corrected.safetensors" if args.corrected else "learned.safetensors")
    if args.adapter:
        path = args.adapter
    else:
        run(
            "direct.handoff",
            "export",
            "--direction",
            args.direction,
            "--fit",
            fit,
            *extra,
            "--out",
            path,
        )
    doc = args.out / "document.txt"
    doc.write_text(row["document"], encoding="utf-8")
    cache = args.out / "cache.safetensors"
    run("direct.handoff", "pack", "--adapter", path, "--document", doc, "--out", cache)
    receiver = args.out / "receiver.json"
    run(
        "direct.handoff",
        "answer",
        "--cache",
        cache,
        "--question",
        row.get("question", QUESTION),
        "--json",
        receiver,
    )
    arm = next((name for name in ("tuned", "expanded") if name in row), None)
    case_arm = ["--case-arm", arm] if arm else []
    run(
        "direct.verify_handoff",
        *case_arm,
        "--direction",
        args.direction,
        "--fit",
        fit,
        *extra,
        "--case",
        first,
        "--cache",
        cache,
        "--receiver",
        receiver,
        "--out",
        args.out / "verified.json",
    )


if __name__ == "__main__":
    main()
