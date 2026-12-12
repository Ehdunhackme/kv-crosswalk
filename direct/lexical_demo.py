"""Export a lexical adapter and verify its packet against the fit on a measured case."""

import argparse
import json
from pathlib import Path
from direct.demo import run
from corpus import QUESTION


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", choices=("forward", "reverse"), required=True)
    p.add_argument("--mode", choices=("causal", "cover"), required=True)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    first = next(
        f
        for f in sorted((args.study / "rows").glob("*.json"))
        if json.loads(f.read_text())["domain"] == "identifier"
    )
    row = json.loads(first.read_text())
    doc = args.out / "document.txt"
    doc.write_text(row["document"])
    adapter = args.out / (args.mode + ".safetensors")
    run(
        "direct.coverage_export",
        "--study",
        args.study,
        "--mode",
        args.mode,
        "--reference",
        args.reference,
        "--out",
        adapter,
    )
    cache = args.out / "cache.safetensors"
    run("direct.handoff", "pack", "--adapter", adapter, "--document", doc, "--out", cache)
    recv = args.out / "receiver.json"
    run("direct.handoff", "answer", "--cache", cache, "--question", QUESTION, "--json", recv)
    run(
        "direct.verify_handoff",
        "--direction",
        args.direction,
        "--fit",
        args.study / (args.mode + ".pt"),
        "--cache",
        cache,
        "--case",
        first,
        "--case-arm",
        args.mode,
        "--receiver",
        recv,
        "--out",
        args.out / "verified.json",
    )


if __name__ == "__main__":
    main()
