"""Generate one answer with optional query-aware repair and a fitted soft adapter."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from research.adaptive_repair import apply_decision, route
from research.inference import decode
from research.soft_transfer import SoftTransfer


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=("forward", "reverse"), required=True)
    parser.add_argument("--run", default="soft-v3")
    parser.add_argument("--backend", choices=("triton", "torch"), default="triton")
    parser.add_argument("--document", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--budget",
        type=int,
        default=0,
        help="Maximum receiver tokens to recompute. Zero disables repair.",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.budget < 0 or args.max_tokens < 1:
        parser.error("Invalid repair or generation budget")
    text = args.document.read_text(encoding="utf-8")
    if not text.strip() or not args.question.strip():
        parser.error("Document and question must be nonempty")
    model = SoftTransfer(args.direction, args.run)
    r = model.runner
    prefix, ids, uncertainty, _ = model.mapped(text, fused=args.backend == "triton")
    plan = route(r, prefix, text, args.question, uncertainty, args.budget)
    apply_decision(r, prefix, ids, plan)
    result = decode(r.dst, r.tt, r.target_name, prefix, args.question, args.max_tokens)
    print(
        json.dumps(
            dict(
                direction=args.direction,
                document_tokens=len(ids),
                repair=asdict(plan),
                text=result["text"],
                finish_reason=result["finish_reason"],
            )
        )
    )


if __name__ == "__main__":
    main()
