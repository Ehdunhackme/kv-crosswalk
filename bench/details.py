"""Write the accompanying tables from the same evidence as the README figures."""

from pathlib import Path
import json
from bench.report import TASKS, NAMES, LENGTHS


def build(folder):
    s = json.loads((folder / "summary.json").read_text())
    selection = json.loads((folder / "selection.json").read_text())["selection"]
    cfg = json.loads((folder / "config.json").read_text())
    lines = [
        "# Public benchmark results",
        "",
        "KV Crosswalk maps a Ministral 3 8B document cache into Qwen3 14B. These runs use one frozen checkpoint, the original complete public documents and no native retries. Each answer uses greedy decoding with a 32-token limit. Dataset item IDs, document fingerprints, output text and scores are available per item. [Raw evidence](evidence/public-bench/) · [Fixed protocol](bench/protocol.md) · [Run instructions](REPRODUCE.md)",
        "",
        "## Public splits and coverage",
        "",
        "The export supports 4,096 Qwen document tokens. A document must fit the cap and both tokenizers must provide contiguous offsets so the mapper can align its bytes. The runner counts length exclusions first. It samples by a deterministic hash and limits each text to four questions. Exclusion counts below are questions. The last column gives the number of distinct selected documents.",
        "",
        "| Evaluation split | Available | Over cap or empty | Ambiguous offsets | Eligible | Tested | Documents |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    split = {
        "boolq": "BoolQ validation",
        "hotpot": "HotpotQA distractor validation",
        "quality": "QuALITY v1.0.1 dev",
        "qasper": "LongBench v1 Qasper test",
    }
    for t in TASKS:
        v = selection[t]
        e = v.get("eligible", 0)
        off = v.get("offsets", 0)
        long = v.get("length", 0)
        lines.append(
            "| "
            + " | ".join(
                map(
                    str,
                    (
                        split[t],
                        e + off + long,
                        long,
                        off,
                        e,
                        v["selected"],
                        v["selected_documents"],
                    ),
                )
            )
            + " |"
        )
    lines += [
        "",
        "BoolQ uses the supplied passage. HotpotQA includes titles and all distractor paragraphs. QuALITY preserves the story and presents its four choices in the question suffix. Qasper preserves the full paper context provided by LongBench. All arms receive task-equivalent instructions using their own tokenizer and chat layout. The Qwen question-only control gets the same question with an empty document. These are subset scores under project prompts. Across the 339 distinct public documents, no full document matched any of the 2,944 adapter-training texts, including after case and whitespace normalization. This check covers the adapter training data. [Overlap audit](evidence/public-bench/overlap.json)",
        "",
        "## Answer quality",
        "",
        "BoolQ and QuALITY score a recognized leading yes/no or A–D label. HotpotQA scores normalized answer token F1, including its yes/no/noanswer rule. Qasper uses the best token F1 across references. The point estimate averages questions. The paired percentile intervals resample whole documents 3,000 times.",
        "",
        "| Task | Qwen question only | Native 8B | Mapped 14B | Native 14B | Mapped minus native 14B (95% interval) | Qwen tokens, median [range] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in TASKS:
        r = s["tasks"][t]
        d = r["transfer_minus_target"]
        lo, hi = r["range_tokens"]
        cells = (
            [NAMES[t]]
            + [f"{r[a]['score']:.1f}" for a in ("empty", "source", "transfer", "target")]
            + [
                f"{d['score']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}]",
                f"{r['median_tokens']:,.0f} [{lo:,}, {hi:,}]",
            ]
        )
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "![Paired public benchmark scores and gaps](figures/public-quality.png)",
        "",
        "## Legal-answer ranking",
        "",
        "This follow-up diagnostic was added after some early QuALITY generations failed to emit a choice. It selects the legal label with the greatest first-token probability, summing the two tested capitalization variants. It uses the same items and prompt as free generation. Ranking can recover the preferred option even when the model puts almost all its probability on other words.",
        "",
        "| Task | Native 8B accuracy | Mapped 14B accuracy | Native 14B accuracy | Qwen question only | Mapped median probability on any legal label |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in ("boolq", "quality"):
        r = s["diagnostic"][t]
        lines.append(
            "| "
            + " | ".join(
                [NAMES[t]]
                + [f"{r[a]['score']:.1f}" for a in ("source", "transfer", "target", "empty")]
                + [f"{100 * r['transfer']['median_allowed_mass']:.2g}%"]
            )
            + " |"
        )
    c = s["diagnostic"]["native_import"]
    lines += [
        "",
        f"As a receiver control, Qwen generated the same answer from its native cache and from the same native KV tensors after reimport on **{c['matched_outputs']}/{c['n']}** sampled cases. Those checks cover each public task and all five length settings.",
        "",
        "## Controlled length sweep",
        "",
        "Each length uses the same 48 additional BoolQ questions, balanced by label. The sender keeps the full relevant passage and adds unrelated BoolQ text. Across the 48 items, 16 put the passage early, 16 in the middle and 16 late. An item's position band stays fixed as the distractors grow. Actual Qwen lengths lie within 16 tokens of the labeled target.",
        "",
        "| Nominal tokens | Native 8B | Mapped 14B | Native 14B | Question only |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for n in LENGTHS:
        r = s["sweep"][str(n)]
        lines.append(
            "| "
            + " | ".join(
                [f"{n:,}"]
                + [f"{r[a]['score']:.1f}" for a in ("source", "transfer", "target", "empty")]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "### Free generation and restricted label selection",
            "",
            "| Qwen tokens | Mapped free accuracy | Mapped yes/no ranking | Free answers starting with yes/no |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for n in LENGTHS:
        a = s["diagnostic"][str(n)]["transfer"]
        lines.append(
            f"| {n:,} | {s['sweep'][str(n)]['transfer']['score']:.1f} | {a['score']:.1f} | {a['valid_greedy_labels']}/48 |"
        )
    lines.extend(
        [
            "",
            "![Free answers, legal-label accuracy and format compliance](figures/label-ranking.png)",
        ]
    )
    d = s["paired_length_change"]["transfer"]
    lines += [
        "",
        f"From 256 to 4,096 tokens, mapped accuracy changed by {d['score']:+.1f} percentage points on the same questions (95% paired interval {d['lo']:+.1f} to {d['hi']:+.1f}).",
        "",
        "![Matched accuracy by context length](figures/context-quality.png)",
        "",
        "## Warm first-token latency",
        "",
        f"The timer starts with a document and question in host memory and ends after greedy first-token selection on one {cfg['gpu']}. Both frozen models and all adapter tensors are resident. Native processes header, document and question in one forward. Transfer tokenizes the input, runs source prefill, maps the cache, imports it and processes the question. CUDA synchronization brackets each measurement. Source and target run serially on one device. Disk serialization, network transport, model loading and queueing are excluded.",
        "",
        "| Qwen tokens | Native 8B p50 | Mapped 14B p50 [IQR] | Native 14B p50 [IQR] | Native / mapped, median paired ratio |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for n in LENGTHS:
        r = s["timing"][str(n)]

        def val(a):
            v = r[a]
            return f"{v['p50']:.1f} [{v['q1']:.1f}, {v['q3']:.1f}]"

        lines.append(
            f"| {n:,} | {r['source']['p50']:.1f} | {val('transfer')} | {val('target')} | {r['median_native_over_mapped']:.2f}× |"
        )
    lines += [
        "",
        "Times are milliseconds. Two additional warmup prompts per length are excluded. The 16 measured documents are paired across arms and lengths. Each document uses a shuffled arm order. A ratio above 1 means transfer was faster. These are measurements of the eager PyTorch implementation at batch one.",
        "",
        "![Measured first-token latency](figures/first-token-latency.png)",
        "",
        f"Environment: Python {cfg['python']}, PyTorch {cfg['torch']}, Transformers {cfg['transformers']}, CUDA {cfg['cuda']}, driver {cfg['driver']}. [Run configuration](evidence/public-bench/config.json) · [Dataset sources](DATA_LICENSE.md) · [OneTriangle’s benchmark framing](https://onetriangle.ai/blog/cache-transfer)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path("BENCHMARKS.md").write_text(build(Path("evidence/public-bench")))
