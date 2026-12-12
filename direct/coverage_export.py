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
    p.add_argument(
        "--mode",
        choices=["expanded", "causal", "cover", "tuned", "precision", "contrast"],
        default="expanded",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads((args.study / "config.json").read_text())
    filename = (
        "adapter.pt"
        if args.mode in ("expanded", "tuned", "precision", "contrast")
        else args.mode + ".pt"
    )
    fit = torch.load(args.study / filename, map_location="cpu", weights_only=True)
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
        shape = ref.get_slice("w").get_shape()
        if args.mode in ("causal", "cover", "precision", "contrast"):
            lexical_mode = "cover" if args.mode in ("precision", "contrast") else args.mode
            if fit.get("lexical_mode") != lexical_mode or fit["lexical_scale"].shape != (
                shape[0],
                1,
                1,
            ):
                raise ValueError("Incorrect lexical architecture")
            shape[1] *= 2
            meta["lexical_mode"] = lexical_mode
            static["lexical_scale"] = fit["lexical_scale"]
        if list(w.shape) != shape or list(b.shape) != ref.get_slice("b").get_shape():
            raise ValueError("Projection geometry differs")
    count = cfg.get("unique_training_ids", cfg.get("calibration_ids"))
    if not torch.equal(static["theta"], fit["theta"]):
        raise ValueError("The alignment gate changed")
    if args.mode in ("tuned", "precision", "contrast"):
        expected = {"precision": 1280, "tuned": 384, "contrast": 1024}[args.mode]
        if args.mode == "contrast":
            if (fit.get("preceding_updates"), cfg.get("preceding_updates")) != (1280, 1280):
                raise ValueError("Expected the frozen 1,280-update initializer")
            meta["preceding_updates"] = "1280"
        if fit.get("answer_updates") != expected or cfg["training_examples"] != expected:
            raise ValueError("Expected a completed answer fit")
        meta["answer_updates"] = str(fit["answer_updates"])
    else:
        if count != 3600:
            raise ValueError("Expected expanded calibration")
        meta["calibration_ids"] = str(count)
    save_packet(args.out, dict(static, w=w, b=b), meta)


if __name__ == "__main__":
    main()
