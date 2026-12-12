"""Recover benchmark strata without changing the frozen evaluation manifest."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import pyarrow.parquet as pq

from bench.fetch import ROOT
from common import write_json


def main():
    manifest = Path('.cache/research-v2/full-manifest.jsonl')
    quality = {}
    for line in (ROOT / 'quality.jsonl').open():
        article = json.loads(line)
        for row in article['questions']:
            hard = int(row['difficult'])
            if hard not in (0, 1):
                raise ValueError('Unexpected QuALITY difficulty label')
            quality[str(row['question_unique_id'])] = 'hard' if hard else 'standard'
    hotpot = {str(row['id']): row['type'] for row in pq.read_table(ROOT / 'hotpot.parquet').to_pylist()}
    passage_path = manifest.parent / 'passage-overlap.json'
    passages = json.loads(passage_path.read_text())
    if passages['inputs'][str(manifest)] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError('Passage audit belongs to a different evaluation manifest')
    counts = Counter()
    records, identities = [], set()
    for line in manifest.open():
        row = json.loads(line)
        identity = (row['task'], row['case'])
        if identity in identities:
            raise ValueError('Duplicate evaluation case identity')
        identities.add(identity)
        if row['task'] == 'quality':
            groups = dict(difficulty=quality[row['case']])
        elif row['task'] == 'hotpot':
            groups = dict(question_type=hotpot[row['case']])
        elif row['task'] == 'qasper':
            empty = [ref.strip().lower() == 'unanswerable' for ref in row['refs']]
            groups = dict(answerability='unanswerable' if all(empty) else 'mixed' if any(empty) else 'answerable')
        else:
            groups = dict(reference_label=row['refs'][0])
        groups['shared_passage'] = ('32_word_match' if passages['evaluation_documents'][row['docid']]
                                    else 'no_32_word_match')
        for dimension, group in groups.items():
            counts[f'{row["task"]}/{dimension}/{group}'] += 1
        records.append(dict(task=row['task'], case=row['case'], groups=groups))
    destination = manifest.parent / 'subgroups.jsonl'
    destination.write_text(''.join(json.dumps(row) + '\n' for row in records))
    write_json(destination.with_suffix('.config.json'), dict(
        manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
        sidecar_sha256=sha256(destination.read_bytes()).hexdigest(), counts=dict(counts),
        sources={str(path): sha256(path.read_bytes()).hexdigest()
                 for path in (ROOT / 'quality.jsonl', ROOT / 'hotpot.parquet', passage_path)},
        note='Analysis strata only; questions, references, prompts and evaluation order are unchanged.'))
    print(json.dumps(dict(counts), indent=2))


if __name__ == '__main__':
    main()
