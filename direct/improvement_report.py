"""Render the follow-up results directly from the two audited summaries."""

import argparse
import json
from pathlib import Path


def render(evidence):
    ans = json.loads((evidence / "answer-fit/summary.json").read_text())
    prior = json.loads((evidence / "lexical/summary.json").read_text())
    out = [
        "# Improving cross-tokenizer KV transfer",
        "",
        "Can a receiver recover the right fact from a translated cache when two IDs differ by one letter? We tested three changes against the original key-corrected mapper. Forward is Ministral 3 8B to Qwen3 14B. Reverse uses the opposite direction. Each direction has its own adapter.",
        "",
        "## Training against the receiver's answers",
        "",
        "Starting from the shipped mapper, we trained a rank-16 update using 256 synthetic manifests and 128 SQuAD training questions. The loss rewarded generating each answer and stopping at the right point, with a second term matching predictions from native receiver prefill. Both language models and the token-alignment gate stayed frozen. At export the update folds into the original projection, so the weight dimensions and receiver packet format stay the same.",
        "",
        "IDs were absent from training. Both 64-case sets ask for North. The 32-case set asks for the other depot whose ID differs by one letter. Every layout includes two versions that exchange the two IDs. Each cell marked exact counts a success only when the receiver generated the requested ID by itself, with no extra words.",
        "",
        "| Direction and set | Shipped exact | Tuned exact | Native exact | Right ID first, shipped → tuned | Both swaps correct, shipped → tuned | Paired exact gain in points (95% interval) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in ("forward", "reverse"):
        for task, label in (
            ("test", "first"),
            ("replication", "repeat"),
            ("other_depot", "other depot"),
        ):
            r = ans[d][task]
            a, b, n = (r[k] for k in ("shipped", "tuned", "native"))
            diff = r["paired_change"]
            out.append(
                f"| {d.title()}, {label} | {a['exact']}/{a['n']} | {b['exact']}/{b['n']} | {n['exact']}/{n['n']} | {a['first_id']} → {b['first_id']} | {a['both_versions']} → {b['both_versions']} of {b['n'] // 2} | {diff['points']:+.1f} ({diff['low']:+.1f}, {diff['high']:+.1f}) |"
            )
    out += [
        "",
        "Token boundaries differ inside the requested ID in half the North-depot prompts. The counts below pool the first and repeat sets. Both groups still require cross-family cache translation.",
        "",
        "| Direction | Same boundaries, shipped → tuned | Different boundaries, shipped → tuned |",
        "| --- | ---: | ---: |",
    ]
    for d in ("forward", "reverse"):
        counts = []
        for group in ("aligned", "mismatched"):
            before, after = (
                sum(ans[d][task][arm][group] for task in ("test", "replication"))
                for arm in ("shipped", "tuned")
            )
            counts.append(f"{before}/64 → {after}/64")
        out.append("| " + " | ".join([d.title()] + counts) + " |")
    out += [
        "",
        "## Passage questions",
        "",
        "Token F1 measures overlap with reference answers (0–100). The first set repeats 20 development questions from the earlier calibration comparison. The fresh set uses different paragraphs and questions from those same 20 articles. Both sets exclude training passages. Each row compares the same prompts with identical decoding.",
        "",
        "| Direction and question set | Shipped F1 | Tuned F1 | Native F1 | Tuned exact answers | Paired F1 gain (95% interval) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in ("forward", "reverse"):
        for task, name in (("qa", "repeated"), ("qa_new", "fresh")):
            r = ans[d][task]
            a, b, n = (r[k] for k in ("shipped", "tuned", "native"))
            diff = r["paired_change"]
            out.append(
                f"| {d.title()}, {name} | {a['f1']:.1f} | {b['f1']:.1f} | {n['f1']:.1f} | {b['exact']}/{b['n']} | {diff['points']:+.1f} ({diff['low']:+.1f}, {diff['high']:+.1f}) |"
            )
    out += [
        "",
        "Intervals are paired percentile bootstraps over independent layouts (16, 16 and 8) or articles (20). They describe prompt sampling with these trained checkpoints. Training-seed variation was not measured.",
        "",
        "## What the two earlier experiments changed",
        "",
        "The coverage experiment refit the affine mapper with 3,600 distinct training IDs, up from 144. In a separate lexical experiment, a second input exposed first-layer source values directly to each deeper map. The causal version reads the most recently completed source token. The offline version can see the rest of the source token containing a receiver row's last byte. Its results assume the sender has the completed prompt.",
        "",
        "| Direction and ID set | Shipped exact | Expanded exact | Causal lexical exact | Offline lexical exact | Native exact |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in ("forward", "reverse"):
        for stage, name in (
            ("coverage", "coverage"),
            ("lexical", "lexical"),
            ("lexical-rep", "lexical repeat"),
        ):
            r = prior[stage][d]
            if stage == "coverage":
                cells = [
                    r["previous"]["strict"],
                    r["expanded"]["strict"],
                    "—",
                    "—",
                    r["native"]["strict"],
                ]
            else:
                cells = [
                    r[k]["strict"] for k in ("shipped", "baseline", "causal", "cover", "native")
                ]
            out.append(
                "| "
                + " | ".join(
                    [f"{d.title()}, {name}"]
                    + [str(x) + "/64" if isinstance(x, int) else x for x in cells]
                )
                + " |"
            )
    out += [
        "",
        "Each experiment uses its own ID sets. Interpret comparisons within the same row. The answer-fit method starts with the original key-corrected mapper and uses additional labeled examples; this design cannot isolate the contribution of the low-rank parameterization from that of the supervision.",
        "",
        "## Where this result applies",
        "",
        "The benchmarks cover one model pair, short English passages and one synthetic manifest format. The native column measures the receiver prefilling the original document. The transfer columns use source KV plus span alignment at the sender; the receiver gets a KV packet and a question. Long context, other scripts, a third model family and end-to-end latency remain open measurements.",
        "",
        "The training protocols, raw generations, checksums and reproduction commands ship with the source. [Answer-fit protocol](direct/answer_fit_protocol.md) · [Raw cases](evidence/answer-fit/) · [Reproduction](REPRODUCE.md) · [Weights](CHECKPOINTS.md)",
    ]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(render(args.evidence))
