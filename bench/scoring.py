import re
from collections import Counter
from direct.data import normalized


def leading_label(task, text):
    pattern = r"^\s*\(?([A-D])(?:\b|\))" if task == "quality" else r"^\s*(yes|no)\b"
    match = re.match(pattern, text, re.IGNORECASE)
    return match.group(1).lower() if match else None


def score(task, text, refs):
    if task in ("boolq", "sweep", "quality"):
        return float(leading_label(task, text) == refs[0].lower())
    pred = normalized(text)

    def f1(ref):
        gold = normalized(ref)
        if (
            task == "hotpot"
            and pred != gold
            and any(v in (["yes"], ["no"], ["noanswer"]) for v in (pred, gold))
        ):
            return 0.0
        hits = sum((Counter(pred) & Counter(gold)).values())
        return 2 * hits / (len(pred) + len(gold)) if hits else 0.0

    return max(f1(r) for r in refs)
