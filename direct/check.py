"""Check native cache reinsertion and the rotary round trip on one held-out document."""

import argparse
import json
from pathlib import Path

import torch
from speculative_encoding import prompts
from speculative_encoding.models import load_model
from speculative_encoding.serving.hf_engine import answer_batch

from common import SOURCE, TARGET, gpu_idle_for_us, write_json
from corpus import QUESTION
from direct.pilot import block, cache_tensor, rope
from common import score_questions, log_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    first = sorted((args.out / "rows").glob("*.json"))[0]
    row = json.loads(first.read_text())
    record = {"case": row["case"], "rotary_max_absolute_roundtrip_error": {}}
    for name in (SOURCE, TARGET):
        gpu_idle_for_us()
        model, tok = load_model(name, device="cuda")
        h = tok.encode(prompts.chat_layout(tok, "system").header, add_special_tokens=False)
        _, neutral, raw = block(model, tok, h, row["document"])
        keys = neutral.reshape(raw.shape)[:, 0]
        restored = rope(model, keys, len(h), False)
        err = (restored - raw[:, 0].float()).abs().max().item()
        assert err < 1e-3, err
        record["rotary_max_absolute_roundtrip_error"][name] = err
        if name == TARGET:
            ids = h + tok.encode(row["document"], add_special_tokens=False)
            prefix = cache_tensor(model, ids)
            split = torch.cat([cache_tensor(model, h), raw], dim=2)
            q = prompts.render_question(
                tok,
                QUESTION,
                metric="free",
                model=TARGET,
                max_tokens=24,
                sampling={"temperature": 0.0},
            )
            scoring, lengths = score_questions(tok, q, [row["answer"], row["decoy"]])
            c, d, g = answer_batch(model, tok, prefix, None, [*scoring, q])
            native_a, native_b, native_g = answer_batch(model, tok, None, ids, [*scoring, q])
            native_margin = log_scores([native_a, native_b], lengths)["margin"]
            margin_diff = abs(log_scores([c, d], lengths)["margin"] - native_margin)
            sa, sb, sg = answer_batch(model, tok, split, None, [*scoring, q])
            record["separate_header_absolute_margin_difference"] = abs(
                log_scores([sa, sb], lengths)["margin"] - native_margin
            )
            record["separate_header_text"] = sg["text"]
            record.update(
                native_text=row["native"]["text"],
                reinserted_text=g["text"],
                absolute_margin_difference=margin_diff,
            )
            assert (
                g["text"] == row["native"]["text"]
                and margin_diff < 1e-5
                and native_g["text"] == g["text"]
            ), record
        del model
    write_json(args.out / "validation.json", record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
