"""Check exact and whitespace-normalized evaluation texts against adapter calibration texts."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from speculative_encoding.models import load_tokenizer
from direct.coverage import dataset
from direct.answer_fit import rows_for_fit
from direct.contrast import training_rows
from direct.precision import records_for_fit


def main():
    pair = SimpleNamespace(st=load_tokenizer("ministral3-8b"), tt=load_tokenizer("qwen3-14b"))
    calibration, _, _ = dataset(pair)
    seen = set(calibration)
    seen.update(r["document"] for r in rows_for_fit() + records_for_fit() + training_rows(pair))
    normalized = {" ".join(d.split()).casefold() for d in seen}
    rows = [
        json.loads(line)
        for line in Path(".cache/public-bench/manifest.jsonl").read_text().splitlines()
    ]
    counts = {}
    for task in sorted({r["task"] for r in rows}):
        docs = {r["doc"] for r in rows if r["task"] == task}
        counts[task] = {
            "unique_documents": len(docs),
            "exact_matches": len(seen & docs),
            "normalized_matches": sum(" ".join(d.split()).casefold() in normalized for d in docs),
        }
    manifest = sha256(
        "\n".join(sorted(sha256(d.encode()).hexdigest() for d in seen)).encode()
    ).hexdigest()
    result = dict(
        unique_adapter_documents=len(seen), training_document_set_sha256=manifest, by_task=counts
    )
    out = Path("evidence/public-bench/overlap.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
