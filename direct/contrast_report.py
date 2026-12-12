"""Audit the independent forward near-miss test and emit its results in plain text."""

import argparse
import json
from pathlib import Path

from direct.coverage_report import read_rows, ID
from direct.precision_report import summarize


def render(summary, live=None):
    s = summary
    first, repeat = (s[t]["tuned"]["exact"] for t in ("first", "repeat"))
    status = "met" if min(first, repeat) >= 126 else "missed"
    out = [
        "# Near-perfect copying on a held-out ID task",
        "",
        f"The final Ministral 3 8B → Qwen3 14B adapter {status} the predeclared 98% goal for unassisted exact copying. It returned {first}/128 and {repeat}/128 correct on the two untouched tests. An observed threshold on finite samples applies to these prompts and checkpoints.",
        "",
        "Each prompt includes a competing ID one letter away. We held the prompts, decoding and receiver fixed for all arms. The baseline is the 1,280-update lexical adapter from the previous experiment. The new adapter adds a rank-16 update using examples with both versions of the fact and a penalty for favoring an incorrect answer token. Both language models remain frozen. The receiver sees the translated cache and the question. The list of possible IDs is used only during training or optional sender-side validation.",
        "",
        "| Test | Previous lexical | New unassisted | Native prefill | New, both swaps correct | Paired gain, percentage points (95% interval) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t, title in (
        ("first", "First holdout"),
        ("repeat", "Second holdout"),
        ("new_format", "Changed layout and depot"),
    ):
        r = s[t]
        n = r["tuned"]["n"]
        diff = r["gain"]
        cells = [f"{r[a]['exact']}/{n}" for a in ("previous", "tuned", "native")]
        out.append(
            "| "
            + " | ".join(
                [
                    title,
                    *cells,
                    f"{r['tuned']['both_swaps']}/{n // 2}",
                    f"{diff['points']:+.1f} ({diff['low']:+.1f}, {diff['high']:+.1f})",
                ]
            )
            + " |"
        )
    out += [
        "",
        "Each main holdout uses 32 independently sampled layouts, each with two tokenizer groups and two swap versions. The changed-format check has eight layouts. Confidence intervals are paired bootstraps over layouts. Single training seed.",
        "",
        "| Both main sets combined | Previous lexical | New | Native |",
        "| --- | ---: | ---: | ---: |",
    ]
    for field, title in (
        ("aligned", "Same ID boundaries"),
        ("mismatched", "Different ID boundaries"),
    ):
        out.append(
            "| "
            + " | ".join(
                [title]
                + [
                    f"{sum(s[t][a][field] for t in ('first', 'repeat'))}/128"
                    for a in ("previous", "tuned", "native")
                ]
            )
            + " |"
        )
    r = s["qa"]
    out += [
        "",
        "## Natural passages",
        "",
        f"On 24 fresh passage questions, answer-token F1 was {r['previous']['f1']:.1f} for the previous lexical adapter, {r['tuned']['f1']:.1f} for the refinement and {r['native']['f1']:.1f} for native Qwen (0–100). The new adapter gave {r['tuned']['exact']}/24 exact answers. All 24 paragraphs and questions were excluded from earlier evaluations. The same development articles can appear in earlier rounds.",
        "",
        "## Optional ID validation at the sender",
        "",
        "A sender that retains the document can check whether the returned ID occurs anywhere in it. For an absent ID it can correct a unique one-character neighbor, or ask the receiver to prefill the original document. The second route requires access to the text and was scored by replaying measured native responses. Neither check detects a real ID assigned to the wrong depot. The unassisted results above use neither check.",
        "",
        "| Test | New unassisted | Sender spelling repair | Native-on-miss replay | Native retries |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for t in ("first", "repeat", "new_format"):
        a = s[t]["tuned"]
        n = a["n"]
        out.append(
            "| "
            + " | ".join(
                [t.replace("_", " ").title()]
                + [
                    f"{a[k]}/{n}"
                    for k in ("exact", "spelling_repair_exact", "fallback_exact", "fallback")
                ]
            )
            + " |"
        )
    out += [
        "",
        "The benchmark uses short inputs and IDs of one shape. End-to-end latency, long contexts and other model families were outside this test. The sender assumes a completed prompt because a source token can cross a receiver-token boundary.",
        "",
        "[Precision study in both directions](PRECISION.md) · [Final training protocol](../direct/contrast_protocol.md) · [Raw cases and packet check](../evidence/contrast/) · [Reproduce](../REPRODUCE.md)",
    ]
    if live:
        counts = {
            key: sum(live[t][key] for t in ("first", "repeat"))
            for key in ("n", "correct", "retried")
        }
        changed = live["new_format"]
        section = [
            "",
            "## Live conditional routing",
            "",
            f"With the exported forward weights, we fed a separate run only the documents and questions and performed each native retry on demand. It answered {counts['correct']}/{counts['n']} main prompts exactly, including {counts['retried']} native retries. On the changed format it answered {changed['correct']}/{changed['n']} exactly with {changed['retried']} retries. A wrong answer that is a real ID can pass the membership check. Both models were resident on one GPU for this verification; serving latency was not measured.",
            "",
            "[Raw live outputs](../evidence/contrast/live-routes.jsonl)",
        ]
        out[-2:-2] = section
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("results/contrast-forward"))
    p.add_argument("--out", type=Path, default=Path("evidence/contrast"))
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "forward.jsonl"
    if not args.audit:
        rows = read_rows(args.runs / "rows")
        dest.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
        (args.out / "config.json").write_bytes((args.runs / "config.json").read_bytes())
    rows = read_rows(dest)
    cfg = json.loads((args.out / "config.json").read_text())
    assert (
        cfg["seed"],
        cfg["training_examples"],
        cfg["preceding_updates"],
        cfg["negative_weight"],
    ) == (140051, 1024, 1280, 0.25)
    previous = []
    for stage in ("answer-fit", "precision"):
        previous.extend(read_rows(args.out.parent / stage / "forward.jsonl"))
    assert not {r["document"] for r in rows} & {r["document"] for r in previous}

    def tested_ids(batch):
        return {v for r in batch if r["domain"] == "identifier" for v in ID.findall(r["document"])}

    assert not tested_ids(rows) & tested_ids(previous)
    summary = summarize(rows)
    snapshot = args.out / "summary.json"
    report = args.out.parent.parent / "docs" / "NEAR-PERFECT.md"
    live_path = args.out / "live-summary.json"
    live = json.loads(live_path.read_text()) if live_path.exists() else None
    if args.audit:
        assert json.loads(snapshot.read_text()) == summary and report.read_text() == render(
            summary, live
        )
        print(
            "Verified 312 independent follow-up cases, scores, routing replay, prior-test separation and report."
        )
    else:
        snapshot.write_text(json.dumps(summary, indent=2) + "\n")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render(summary, live))


if __name__ == "__main__":
    main()
