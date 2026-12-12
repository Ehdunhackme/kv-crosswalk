"""Attach passage-match strata to an unchanged evaluation manifest."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from common import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    manifest_hash = sha256(args.manifest.read_bytes()).hexdigest()
    if audit['inputs'][str(args.manifest)] != manifest_hash:
        raise ValueError('Passage audit and evaluation manifest differ')
    records, seen, counts = [], set(), Counter()
    for line in args.manifest.open():
        row = json.loads(line)
        identity = (row['task'], row['case'])
        if identity in seen:
            raise ValueError('Duplicate case identity')
        seen.add(identity)
        label = '32_word_match' if audit['evaluation_documents'][row['docid']] else 'no_32_word_match'
        records.append(dict(task=row['task'], case=row['case'], groups=dict(shared_passage=label)))
        counts[f'{row["task"]}/{label}'] += 1
    args.out.write_text(''.join(json.dumps(record) + '\n' for record in records))
    write_json(args.out.with_suffix('.config.json'), dict(manifest_sha256=manifest_hash,
               sidecar_sha256=sha256(args.out.read_bytes()).hexdigest(), counts=dict(counts),
               sources={str(args.audit): sha256(args.audit.read_bytes()).hexdigest()},
               note='Phrase-match sensitivity analysis only. No benchmark question is removed.'))
    print(json.dumps(dict(cases=len(records), matched=sum(v for k, v in counts.items() if k.endswith('/32_word_match')))))


if __name__ == '__main__':
    main()
