"""Compare a separate sender's packet with the research implementation."""

import argparse
import json
from pathlib import Path
import torch
from common import gpu_idle_for_us, write_json
from direct.handoff import read_packet
from direct.study import ModelPair, PAIRS, load_adapter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction", required=True, choices=PAIRS)
    p.add_argument("--fit", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--correction", choices=["keys", "values"])
    p.add_argument(
        "--case-arm", choices=["learned", "keys", "values", "expanded", "causal", "cover", "tuned"]
    )
    p.add_argument("--case", required=True, type=Path)
    p.add_argument("--receiver", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    gpu_idle_for_us()
    row = json.loads(args.case.read_text())
    receiver = json.loads(args.receiver.read_text())
    pair = ModelPair(args.direction)
    fit = (
        torch.load(args.fit, map_location="cuda", weights_only=True)[args.correction]
        if args.correction
        else load_adapter(args.fit, pair)
    )
    reference = pair.map_cache(
        pair.capture(row["document"]), pair.receiver_spans(row["document"]), "learned", fit
    )
    _, tensors = read_packet(args.cache, "kv-crosswalk-cache-v1")
    actual = tensors["kv"].to(reference.device)
    error = (actual.float() - reference.float()).abs().max().item()
    result = dict(
        case=row["case"],
        expected=row["answer"],
        study_output=row[args.case_arm or args.correction or "learned"]["text"],
        max_cache_abs_diff=error,
        bit_equal=bool(torch.equal(actual, reference)),
        receiver=receiver,
    )
    if (
        not result["bit_equal"]
        or receiver["text"] != row[args.case_arm or args.correction or "learned"]["text"]
    ):
        raise ValueError(f"Independent handoff disagrees: {result}")
    write_json(args.out, result)


if __name__ == "__main__":
    with torch.no_grad():
        main()
