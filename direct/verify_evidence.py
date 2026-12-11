"""Check cohort isolation, frozen predictions, packet traces, and the shipped summary."""

import argparse
import json
from pathlib import Path

from direct.report import rows, summary


def audit(root):
    for d in ("forward", "reverse"):
        cohorts = [
            rows(root / (name + ".jsonl"))
            for name in (d, "repair-" + d, "recolor-" + d, "replicate-" + d)
        ]
        ids_seen = set()
        documents = set()
        for cohort in cohorts:
            ids = [r for r in cohort if "answer" in r]
            now_ids = {r["answer"] for r in ids}
            now_docs = {r["document"] for r in ids}
            if ids_seen & now_ids or documents & now_docs:
                raise ValueError("Identifier leakage between evaluation seeds")
            ids_seen.update(now_ids)
            documents.update(now_docs)
        for label in ("packet-", "packet-corrected-"):
            packet = json.loads((root / (label + d + ".json")).read_text())
            rr = packet["receiver"]
            if not (
                packet["bit_equal"]
                and packet["max_cache_abs_diff"] == 0
                and rr["text"] == packet["study_output"]
                and rr["packet_tensors"] == ["kv"]
                and rr["receiver_forward_lengths"][0] == rr["question_tokens"]
                and all(n == 1 for n in rr["receiver_forward_lengths"][1:])
            ):
                raise ValueError("Receiver audit failed")
        old = {r["case"]: r for r in cohorts[0] if r["domain"] == "squad"}
        for r in cohorts[-1]:
            if r["domain"] == "squad":
                for method in ("learned", "native"):
                    if r[method]["text"] != old[r["case"]][method]["text"]:
                        raise ValueError("Frozen comparison changed text")
    if summary(root) != json.loads((root / "summary.json").read_text()):
        raise ValueError("Bundled summary differs from recomputed statistics")
    print(
        "Verified cohort separation, frozen QA outputs, independent receiver traces and all summary tables."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path, nargs="?", default=Path("evidence"))
    audit(p.parse_args().evidence)
