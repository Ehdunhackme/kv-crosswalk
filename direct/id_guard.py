"""Check a manifest identifier at the sender using only the set of strings in the document."""

import argparse
import json
from pathlib import Path
import re

TOKEN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{3}-[A-Z]{3}-[0-9]{2}(?![A-Za-z0-9])")


def check_identifier(document, generated):
    value = generated.strip()
    candidates = set(TOKEN.findall(document))
    if value in candidates:
        return "present", value
    if TOKEN.fullmatch(value):
        near = [
            candidate
            for candidate in candidates
            if sum(x != y for x, y in zip(candidate, value, strict=True)) == 1
        ]
        if len(near) == 1:
            return "one_edit", near[0]
    return "unresolved", value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--document", type=Path, required=True)
    p.add_argument("--generated", required=True)
    args = p.parse_args()
    status, value = check_identifier(args.document.read_text(encoding="utf-8"), args.generated)
    print(json.dumps(dict(status=status, value=value)))


if __name__ == "__main__":
    main()
