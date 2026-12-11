"""Export a refit while retaining the release's audited, text-independent header and RoPE tables."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from direct.handoff import save_packet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads((args.study / "config.json").read_text())
    fit = torch.load(args.study / "adapter.pt", map_location="cpu", weights_only=True)
    with safe_open(args.reference, framework="pt", device="cpu") as ref:
        meta = ref.metadata()
        if (meta["format"], meta["method"], meta["correction"]) != (
            "kv-crosswalk-adapter-v1",
            "learned",
            "keys",
        ):
            raise ValueError("Expected a released key-corrected reference adapter")
        for key in ("source", "target"):
            if fit[key] != cfg[key] or fit[key] != meta[key]:
                raise ValueError("Reference direction differs from the refit")
        static = {k: ref.get_tensor(k) for k in ("header", "streams", "cos", "sin", "theta")}
        w, b = fit["maps"]["learned"]
        if (
            list(w.shape) != ref.get_slice("w").get_shape()
            or list(b.shape) != ref.get_slice("b").get_shape()
        ):
            raise ValueError("Projection geometry differs")
    if not torch.equal(static["theta"], fit["theta"]) or cfg["unique_training_ids"] != 3600:
        raise ValueError("Expected the frozen gate and expanded calibration")
    meta["calibration_ids"] = str(cfg["unique_training_ids"])
    save_packet(args.out, dict(static, w=w, b=b), meta)


if __name__ == "__main__":
    main()
