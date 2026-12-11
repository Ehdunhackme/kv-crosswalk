from collections import Counter, defaultdict
from hashlib import sha256
import json
import zipfile
import pyarrow.parquet as pq
from speculative_encoding.models import load_tokenizer
from direct.alignment import byte_spans
from bench.fetch import ROOT

LIMITS = {"boolq": 128, "hotpot": 128, "quality": 96, "qasper": 96}
LENGTHS = (256, 512, 1024, 2048, 4096)


def digest(s):
    return sha256(s.encode()).hexdigest()


def item(task, key, doc, q, refs):
    return dict(task=task, case=str(key), docid=digest(doc), doc=doc, question=q, refs=refs)


def candidates():
    for i, r in enumerate(pq.read_table(ROOT / "boolq.parquet").to_pylist()):
        yield item(
            "boolq",
            i,
            r["passage"],
            r["question"].rstrip("?") + "? Answer only yes or no.",
            ["yes" if r["answer"] else "no"],
        )
    for r in pq.read_table(ROOT / "hotpot.parquet").to_pylist():
        c = r["context"]
        doc = "\n\n".join(
            t + "\n" + "".join(lines) for t, lines in zip(c["title"], c["sentences"], strict=True)
        )
        yield item(
            "hotpot", r["id"], doc, r["question"] + " Give only the short answer.", [r["answer"]]
        )
    for line in (ROOT / "quality.jsonl").open():
        r = json.loads(line)
        for q in r["questions"]:
            options = "\n".join(f"{c}. {v}" for c, v in zip("ABCD", q["options"], strict=True))
            yield item(
                "quality",
                q["question_unique_id"],
                r["article"],
                q["question"] + "\n" + options + "\nGive only the letter A, B, C or D.",
                ["ABCD"[int(q["gold_label"]) - 1]],
            )
    with zipfile.ZipFile(ROOT / "longbench.zip") as z:
        for line in z.open("data/qasper.jsonl"):
            r = json.loads(line)
            q = (
                r["input"]
                + " Answer concisely from the paper. If the paper does not answer the question, reply unanswerable."
            )
            yield item("qasper", r["_id"], r["context"], q, r["answers"])


def lengths(doc, st, tt):
    t = tt(doc, add_special_tokens=False, return_offsets_mapping=True)
    n = len(t["input_ids"])
    if n > 4096 or not n:
        return "length", 0, n
    s = st(doc, add_special_tokens=False, return_offsets_mapping=True)
    try:
        byte_spans(doc, t["offset_mapping"])
        byte_spans(doc, s["offset_mapping"])
    except ValueError:
        return "offsets", len(s["input_ids"]), n
    return "eligible", len(s["input_ids"]), n


def extend(row, words, goal, where, tt):
    def construct(n):
        cut = (0, n // 2, n)[where]
        return "\n\n".join(
            part for part in (" ".join(words[:cut]), row["doc"], " ".join(words[cut:n])) if part
        )

    lo, hi = 0, len(words)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        n = len(tt.encode(construct(mid), add_special_tokens=False))
        if n <= goal:
            lo = mid
        else:
            hi = mid
    return construct(lo)


def main():
    st, tt = (load_tokenizer(n) for n in ("ministral3-8b", "qwen3-14b"))
    cache = {}
    groups = defaultdict(list)
    exclusions = defaultdict(Counter)
    for r in candidates():
        if r["docid"] not in cache:
            cache[r["docid"]] = lengths(r["doc"], st, tt)
        status, ns, nt = cache[r["docid"]]
        exclusions[r["task"]][status] += 1
        if status == "eligible":
            groups[r["task"]].append(dict(r, source_tokens=ns, target_tokens=nt))
    selected = []
    for task, rs in groups.items():
        per = Counter()
        for r in sorted(rs, key=lambda x: digest("26091/" + task + "/" + x["case"])):
            if per[r["docid"]] >= 4:
                continue
            per[r["docid"]] += 1
            selected.append(r)
            if sum(per.values()) >= LIMITS[task]:
                break
        exclusions[task].update(selected=sum(per.values()), selected_documents=len(per))
    forbidden = {r["docid"] for r in selected}
    short = [
        r
        for r in groups["boolq"]
        if r["docid"] not in forbidden and r["target_tokens"] <= 140 and r["doc"].isascii()
    ]
    short.sort(key=lambda r: digest("sweep/" + r["case"]))
    labels = Counter()
    seeds = []
    for r in short:
        ans = r["refs"][0]
        if labels[ans] < 24 and r["docid"] not in forbidden:
            seeds.append(r)
            labels[ans] += 1
            forbidden.add(r["docid"])
        if len(seeds) == 48:
            break
    fillers = [r for r in groups["boolq"] if r["docid"] not in forbidden and r["doc"].isascii()]
    assert len(seeds) == 48
    sweep = []
    for i, r in enumerate(seeds):
        ranked = sorted(fillers, key=lambda f: digest("distractors/" + r["case"] + "/" + f["case"]))
        words = []
        for f in ranked:
            if r["doc"] in f["doc"] or f["doc"] in r["doc"]:
                continue
            words += f["doc"].split()
            if len(words) > 6000:
                break
        for target in LENGTHS:
            doc = extend(r, words, target, i % 3, tt)
            status, ns, nt = lengths(doc, st, tt)
            assert status == "eligible" and target - 16 <= nt <= target and r["doc"] in doc
            sweep.append(
                dict(
                    r,
                    task="sweep",
                    case=f"{r['case']}-{target}",
                    doc=doc,
                    docid=digest(doc),
                    base_id=r["case"],
                    position=("early", "middle", "late")[i % 3],
                    nominal=target,
                    source_tokens=ns,
                    target_tokens=nt,
                )
            )
    out = ROOT / "manifest.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected + sweep))
    info = dict(
        selection=exclusions,
        file_sha256=sha256(out.read_bytes()).hexdigest(),
        sweep_items=len(sweep),
        sweep_labels=labels,
    )
    (ROOT / "selection.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
