"""Run the cache receiver, then optionally validate a manifest ID at the sender."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from direct.id_guard import check_identifier


def child(module, *args):
    stdout = subprocess.check_output([sys.executable, "-m", module, *map(str, args)], text=True)
    return json.loads(stdout.strip().splitlines()[-1])


def native_result(target, document, question):
    import torch
    from common import gpu_idle_for_us
    from speculative_encoding import prompts
    from speculative_encoding.models import load_model
    from speculative_encoding.serving.hf_engine import answer_batch

    gpu_idle_for_us()
    with torch.no_grad():
        model, tokenizer = load_model(target, device="cuda", check=False)
        header = prompts.chat_layout(tokenizer, "system").header
        ids = tokenizer.encode(header, add_special_tokens=False) + tokenizer.encode(
            document.read_text(encoding="utf-8"), add_special_tokens=False
        )
        q = prompts.render_question(
            tokenizer,
            question,
            model=target,
            metric="free",
            max_tokens=32,
            sampling={"temperature": 0.0},
        )
        return {
            "text": answer_batch(model, tokenizer, None, ids, [q])[0]["text"],
            "native_prefix_tokens": len(ids),
        }


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("check", "native"):
        entry = sub.add_parser(name)
        entry.add_argument("--document", type=Path, required=True)
        entry.add_argument("--question", required=True)
        if name == "native":
            entry.add_argument("--target", choices=("qwen3-14b", "ministral3-8b"), required=True)
        else:
            entry.add_argument("--cache", type=Path, required=True)
            entry.add_argument("--policy", choices=("spelling", "native-on-miss"), required=True)
    args = p.parse_args()
    if args.cmd == "native":
        print(json.dumps(native_result(args.target, args.document, args.question)))
        return
    receiver = child("direct.handoff", "answer", "--cache", args.cache, "--question", args.question)
    status, repaired = check_identifier(args.document.read_text(encoding="utf-8"), receiver["text"])
    record = {
        "target": receiver["target"],
        "raw": receiver["text"],
        "validation": status,
        "native_prefix_tokens": 0,
    }
    if status == "present":
        record.update(route="cache", text=receiver["text"])
    elif args.policy == "spelling":
        record.update(route=status, text=repaired)
    else:
        native = child(
            "direct.guarded_answer",
            "native",
            "--target",
            receiver["target"],
            "--document",
            args.document,
            "--question",
            args.question,
        )
        record.update(route="native", **native)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
