"""Audit matched precision cohorts and the optional sender-side validation policies."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from direct.coverage_report import ID, read_rows
from direct.data import qa_score
from direct.id_guard import check_identifier
from direct.report import paired

SIZES = {"first": 128, "repeat": 128, "new_format": 32, "qa": 24}
ARMS = ("native", "previous", "tuned")


def id_scores(rows, arm):
    counts = Counter()
    swaps = {}
    for row in rows:
        text = row[arm]["text"]
        gold = row["answer"]
        correct = text.strip() == gold
        hit = ID.search(text)
        assert (
            correct == row[arm]["strict"] and bool(hit and hit.group() == gold) == row[arm]["first"]
        )
        counts["exact"] += correct
        counts[row["group"]] += correct
        key = (row["pair"], row["group"])
        swaps[key] = swaps.get(key, True) and correct
        status, value = check_identifier(row["document"], text)
        counts["spelling_repair_exact"] += value == gold
        counts["repaired"] += status == "one_edit"
        counts["fallback"] += status != "present"
        counts["fallback_exact"] += correct if status == "present" else row["native"]["strict"]
        counts["valid_but_wrong"] += status == "present" and not correct
    counts["both_swaps"] = sum(swaps.values())
    return dict(counts, n=len(rows))


def summarize(rows):
    assert len(rows) == sum(SIZES.values()) and len(set(r["case"] for r in rows)) == len(rows)
    out, seen = {}, set()
    for task, count in SIZES.items():
        group = [r for r in rows if r["task"] == task]
        assert len(group) == count
        if task == "qa":
            assert len({r["article"] for r in group}) == count
            for arm in ARMS:
                for row in group:
                    for k, value in qa_score(row[arm]["text"], row["refs"]).items():
                        assert row[arm][k] == value
            out[task] = {
                a: dict(
                    f1=100 * mean(r[a]["f1"] for r in group),
                    exact=sum(r[a]["em"] for r in group),
                    n=count,
                )
                for a in ARMS
            }
            out[task]["gain"] = paired(group, "f1", "article", "tuned", "previous")
        else:
            keys = {(r["pair"], r["group"], r["version"]) for r in group}
            assert keys == {
                (p, g, v)
                for p in range(count // 4)
                for g in ("aligned", "mismatched")
                for v in (0, 1)
            }
            codes = {v for r in group for v in ID.findall(r["document"])}
            assert not seen & codes
            seen.update(codes)
            out[task] = {arm: id_scores(group, arm) for arm in ARMS}
            out[task]["gain"] = paired(group, "strict", "pair", "tuned", "previous")
    return out


def markdown(summary):
    lines = [
        "# Exact ID copying across tokenizers",
        "",
        "We defined near-perfect as at least 126 exact responses on each of two 128-prompt tests (98%). The forward adapter maps Ministral 3 8B to Qwen3 14B. The reverse adapter maps Qwen to Ministral. Each test includes 32 independent layouts, each with two tokenizer groups and both versions of a one-letter ID swap.",
        "",
        "| Direction and set | Previous | New | Native | Both swaps correct, new | New minus previous, percentage points (95% interval) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d, s in summary.items():
        for task in ("first", "repeat", "new_format"):
            r = s[task]
            cells = [f"{r[a]['exact']}/{r[a]['n']}" for a in ("previous", "tuned", "native")]
            diff = r["gain"]
            n = r["tuned"]["n"]
            lines.append(
                f"| {d.title()}, {task.replace('_', ' ')} | "
                + " | ".join(cells)
                + f" | {r['tuned']['both_swaps']}/{n // 2} | {diff['points']:+.1f} ({diff['low']:+.1f}, {diff['high']:+.1f}) |"
            )
    lines += [
        "",
        "The new-format prompts change both the record layout and the requested depot. Score changes there can reflect either. Intervals use a paired bootstrap over layouts or articles, keeping all versions of a layout together. Only one training seed was tested.",
        "",
        "## Where tokenization differed",
        "",
        "| Direction | Same ID boundaries, previous → new | Different ID boundaries, previous → new |",
        "| --- | ---: | ---: |",
    ]
    for d, s in summary.items():
        cells = []
        for field in ("aligned", "mismatched"):
            counts = [
                sum(s[t][a][field] for t in ("first", "repeat")) for a in ("previous", "tuned")
            ]
            cells.append(f"{counts[0]}/128 → {counts[1]}/128")
        lines.append("| " + " | ".join([d.title(), *cells]) + " |")
    lines += [
        "",
        "## Unseen passage questions",
        "",
        "Answer token F1 ranges from 0 to 100. Each of the 24 questions comes from a different SQuAD development article and a previously unused paragraph.",
        "",
        "| Direction | Previous F1 | New F1 | Native F1 | New exact |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for d, s in summary.items():
        r = s["qa"]
        lines.append(
            f"| {d.title()} | {r['previous']['f1']:.1f} | {r['tuned']['f1']:.1f} | {r['native']['f1']:.1f} | {r['tuned']['exact']}/24 |"
        )
    lines += [
        "",
        "## Sender-side checks on the 256 primary ID prompts",
        "",
        "The sender can compare the output with the unordered set of IDs in its document. One option repairs a uniquely identifiable one-character error and otherwise keeps the output. Another accepts any exact ID in the document and reruns native prefill for the rest. The latter numbers replay each case's separately measured native answer; latency was not measured. Either policy can accept a different depot's real ID. Open-ended passage answers use neither policy.",
        "",
        "| Direction and adapter | Unassisted | Sender spelling repair | Native fallback replay | Requests routed to native |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for d, s in summary.items():
        for a in ("previous", "tuned"):
            sums = [
                sum(s[t][a][k] for t in ("first", "repeat"))
                for k in ("exact", "spelling_repair_exact", "fallback_exact", "fallback")
            ]
            lines.append(
                "| " + " | ".join([f"{d.title()}, {a}"] + [f"{v}/256" for v in sums]) + " |"
            )
    lines += [
        "",
        "## What changed",
        "",
        "The new adapter reads each deeper source stream plus the first-layer value of the source token covering the receiver token's final byte. It uses the completed source prompt and doubles the input width of its projection. We trained a rank-16 update on 1,024 synthetic manifests and 256 labeled passage questions. Both base models stayed frozen. The test compares the complete change against the earlier 384-update adapter, so it does not identify which part caused the gain. The receiver receives only the translated KV packet and the question on the ordinary transfer path.",
        "",
        "The data cover short English passages, one model pair, and a structured ID format. The exported tables support up to 4,096 receiver document tokens; the study did not establish accuracy at that length.",
        "",
        "[Fixed experiment protocol](../direct/precision_protocol.md) · [Case-level answers](../evidence/precision/) · [Reproduction](../REPRODUCE.md)",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("evidence/precision"))
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    summary, prompts = {}, {}
    for d in ("forward", "reverse"):
        src = args.runs / f"precision-{d}"
        packet = args.out / f"{d}.jsonl"
        if not args.audit:
            rows = read_rows(src / "rows")
            packet.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
            (args.out / f"{d}-config.json").write_bytes((src / "config.json").read_bytes())
        rows = read_rows(packet)
        cfg = json.loads((args.out / f"{d}-config.json").read_text())
        direction = (
            ("ministral3-8b", "qwen3-14b") if d == "forward" else ("qwen3-14b", "ministral3-8b")
        )
        assert (cfg["source"], cfg["target"]) == direction
        assert (cfg["training_examples"], cfg["seed"], cfg["rank"], cfg["lexical_mode"]) == (
            1280,
            110021,
            16,
            "cover",
        )
        previous = read_rows(args.out.parent / "answer-fit" / f"{d}.jsonl")
        assert not {r["document"] for r in rows} & {r["document"] for r in previous}
        assert not {
            v for r in rows if r["domain"] == "identifier" for v in ID.findall(r["document"])
        } & {v for r in previous if r["domain"] == "identifier" for v in ID.findall(r["document"])}
        summary[d] = summarize(rows)
        prompts[d] = {
            r["case"]: (r["document"], r["question"], r.get("answer", r.get("refs"))) for r in rows
        }
    assert prompts["forward"] == prompts["reverse"]
    snapshot = args.out / "summary.json"
    report = args.out.parent.parent / "docs" / "PRECISION.md"
    if args.audit:
        assert json.loads(snapshot.read_text()) == summary and report.read_text() == markdown(
            summary
        )
        print("Verified 624 case records, matched prompts, scoring, route replay and report.")
    else:
        snapshot.write_text(json.dumps(summary, indent=2) + "\n")
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(markdown(summary))


if __name__ == "__main__":
    main()
