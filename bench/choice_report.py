from collections import Counter
from statistics import median
from bench.report import ARMS, estimates
from bench.scoring import leading_label


def choice_summaries(base, ranked, controls):
    primary = {(r["task"], r["case"]): r for r in base}
    assert len(ranked) == len([r for r in base if r["task"] in ("boolq", "quality", "sweep")])
    assert len({(r["task"], r["case"]) for r in ranked}) == len(ranked)
    groups = {"boolq": [], "quality": [], **{str(n): [] for n in (256, 512, 1024, 2048, 4096)}}
    for r in ranked:
        row = primary[(r["task"], r["case"])]
        assert r["docid"] == row["docid"] and r["refs"] == row["refs"]
        rec = dict(row)
        for a in ARMS:
            result = r[a]
            m = result["mass"]
            assert set(m) == (set("abcd") if r["task"] == "quality" else {"yes", "no"})
            assert all(0 <= v <= 1 for v in m.values()) and sum(m.values()) < 1.00001
            assert result["label"] == max(m, key=m.get)
            rec[a] = {
                "score": float(result["label"] == r["refs"][0].lower()),
                "mass": sum(m.values()),
            }
        groups[str(row["nominal"]) if r["task"] == "sweep" else r["task"]].append(rec)
    s = {}
    for t, rs in groups.items():
        s[t] = estimates(rs, "base_id" if t.isdigit() else "docid")
        for a in ARMS:
            s[t][a]["median_allowed_mass"] = median(r[a]["mass"] for r in rs)
        for a in ARMS:
            s[t][a]["valid_greedy_labels"] = sum(
                leading_label(t, r[a]["text"]) is not None
                for r in base
                if str(r.get("nominal", r["task"])) == t
            )
    assert len(controls) == 38 and len({(r["task"], r["case"]) for r in controls}) == 38
    counts = Counter()
    for c in controls:
        r = primary[(c["task"], c["case"])]
        assert c["native"] == r["target"]["text"] and r["target_tokens"] == c["target_tokens"]
        assert c["equal"] == (c["native"] == c["imported"])
        counts[str(r.get("nominal", r["task"]))] += 1
    assert all(counts[t] == 2 for t in ("boolq", "hotpot", "qasper", "quality")) and all(
        counts[str(k)] == 6 for k in (256, 512, 1024, 2048, 4096)
    )
    s["native_import"] = {"matched_outputs": sum(r["equal"] for r in controls), "n": len(controls)}
    return s
