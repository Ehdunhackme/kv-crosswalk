"""Generate balanced exact-recall cases using the two tokenizers' real offsets."""
import random
import string

SHOPS = ("North", "South", "West", "East", "Central", "Hill")
QUESTION = "What is the confirmation ID for the North depot? Reply with only the exact ID, preserving the case and hyphens."
MARK = "Confirmation ID: "


def code(rng):
    def letters():
        return "".join(rng.choices(string.ascii_uppercase, k=3))
    return f"{letters()}-{letters()}-{rng.randrange(100):02d}"


def boundaries(tokenizer, text, start, end):
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return {b-start for a, b in offsets if b>a and start < b < end}


def make_cases(source_tok, target_tok, n, seed):
    rng = random.Random(seed)
    used = set()
    groups = {"aligned": [], "mismatched": []}
    for i in range(12000):
        value = code(rng)
        if value in used:
            continue
        used.add(value)
        sample = MARK + value + "."
        a, b = (boundaries(tok, sample, len(MARK), len(MARK)+len(value)) for tok in (source_tok, target_tok))
        key = "aligned" if a == b else "mismatched"
        if len(groups[key]) < 2*n:
            groups[key].append(value)
        if min(map(len,groups.values())) == 2*n:
            break
    if min(map(len,groups.values())) < 2*n:
        raise RuntimeError(f"Insufficient distinct IDs in a group: {[(k,len(v)) for k,v in groups.items()]}")
    cases = []
    for pair in range(n):
        names = list(SHOPS)
        rng.shuffle(names)
        others = {name: code(rng) for name in names if name != "North"}
        before = "Dispatch manifest. Each depot has a unique confirmation ID.\n"
        template = before + "\n".join(f"{name} depot. {MARK}" + ("{id}" if name=="North" else others[name]) + "." for name in names)
        for group in groups:
            for version in range(2):
                answer = groups[group][pair*2+version]
                doc = template.format(id=answer)
                start = doc.index(f"North depot. {MARK}") + len(f"North depot. {MARK}")
                sa, ta = (boundaries(tok, doc, start, start+len(answer)) for tok in (source_tok,target_tok))
                if ("aligned" if sa==ta else "mismatched") != group or answer in others.values():
                    raise ValueError("In-context token boundaries or distractors changed the case.")
                cases.append(dict(case=f"{pair:03d}-{group}-{version}", pair=pair, version=version,
                                  group=group, document=doc, answer=answer,
                                  source_boundaries=sorted(sa), target_boundaries=sorted(ta)))
    return cases
