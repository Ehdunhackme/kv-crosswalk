"""One-letter ID swaps for the cross-tokenizer exact-recall benchmark."""
import random
import string

from corpus import MARK, SHOPS, boundaries, code


def render(names, records):
    header = "Dispatch manifest. Each depot has a unique confirmation ID.\n"
    return header + "\n".join(f"{name} depot. {MARK}{records[name]}." for name in names)


def inspect_id(tokenizers, doc, name, answer):
    prefix = f"{name} depot. {MARK}"
    start = doc.index(prefix) + len(prefix)
    assert doc[start:start + len(answer)] == answer
    return tuple(boundaries(tok, doc, start, start + len(answer)) for tok in tokenizers)


def make_one_letter_cases(source_tok, target_tok, n, seed):
    rng = random.Random(seed)
    tokenizers = (source_tok, target_tok)
    positions = [0, 1, 2, 4, 5, 6]
    used_ids = set()
    cases = []
    for pair in range(n):
        if pair % len(positions) == 0:
            rng.shuffle(positions)
        pos = positions[pair % len(positions)]
        names = list(SHOPS)
        rng.shuffle(names)
        other = rng.choice([name for name in names if name != "North"])
        fixed = {}
        for name in names:
            if name in ("North", other):
                continue
            value = code(rng)
            while value in used_ids:
                value = code(rng)
            used_ids.add(value)
            fixed[name] = value
        pending = {"aligned", "mismatched"}
        for _ in range(12000):
            first = code(rng)
            letter = rng.choice(string.ascii_uppercase.replace(first[pos], ""))
            second = first[:pos] + letter + first[pos + 1:]
            if first in used_ids or second in used_ids:
                continue
            versions = []
            labels = []
            for answer, decoy in ((first, second), (second, first)):
                doc = render(names, {**fixed, "North": answer, other: decoy})
                sa, ta = inspect_id(tokenizers, doc, "North", answer)
                if sa == ta:
                    labels.append("aligned")
                elif (sa ^ ta).intersection({pos, pos + 1}):
                    labels.append("mismatched")
                else:
                    break
                versions.append(dict(document=doc, answer=answer, decoy=decoy,
                                     source_boundaries=sorted(sa), target_boundaries=sorted(ta)))
            if len(labels) != 2 or labels[0] != labels[1] or labels[0] not in pending:
                continue
            group = labels[0]
            for version, row in enumerate(versions):
                cases.append(dict(case=f"{pair:03d}-{group}-{version}", pair=pair, version=version,
                                  group=group, edit_index=pos, decoy_depot=other, **row))
            used_ids.update((first, second))
            pending.remove(group)
            if not pending:
                break
        if pending:
            raise RuntimeError(f"Unable to generate {sorted(pending)} for edit position {pos}")
    return cases
