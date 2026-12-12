"""Check placement and distinguish finding an identifier from listing alternatives."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from common import write_json
from research.metrics import score_result
from research.report import interval


UUID = re.compile(r'(?<![0-9a-f])[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?![0-9a-f])', re.I)
NUMBER = re.compile(r'(?<!\d)\d{7}(?!\d)')


def location(row):
    doc = row['doc']
    offsets = []
    for ref in row['refs']:
        marker = ' is: ' + ref + '.'
        if doc.count(marker) != 1:
            return 'ambiguous'
        start = doc.index(marker) + len(' is: ')
        offsets.append(len(doc[:start].encode()) / len(doc.encode()))
    if len(offsets) != 1:
        return 'multiple'
    return ('early', 'middle', 'late')[min(2, int(offsets[0] * 3))]


def identifier_set(row, text):
    expected = {s.lower() for s in row['refs']}
    pattern = UUID if UUID.fullmatch(row['refs'][0]) else NUMBER
    if not expected or not all(pattern.fullmatch(item) for item in expected):
        raise ValueError('Unexpected identifier format')
    echoed_keys = {s.lower() for s in pattern.findall(row['question'])} - expected
    observed = {s.lower() for s in pattern.findall(text)} - echoed_keys
    return float(observed == expected), bool(observed - expected)


def analyze(manifest, folder=None):
    digest = sha256(manifest.read_bytes()).hexdigest()
    counts, lengths, positions = Counter(), defaultdict(list), {}
    stats = defaultdict(list)
    if folder:
        config = json.loads((folder / 'config.json').read_text())
        if config['manifest_sha256'] != digest or config['limit']:
            raise ValueError('Manifest changed or a partial evaluation was supplied')
    for line in manifest.open():
        row = json.loads(line)
        task = row['task']
        if folder and task not in config['tasks']:
            continue
        for model, length in row['lengths'].items():
            lengths[task + '/' + model].append(length)
        if not task.startswith('ruler_niah_'):
            continue
        position = location(row)
        identity = (task, row['case'])
        if identity in positions:
            raise ValueError('Duplicate needle case')
        positions[identity] = position
        counts[task + '/' + position] += 1
        identifier_set(row, '')
        if folder is None:
            continue
        for arm in config['arms']:
            path = folder / task / arm / (sha256(row['case'].encode()).hexdigest() + '.json')
            result = json.loads(path.read_text())
            if ((result['case'], result['docid'], result['arm'], result['task'], result['status']) !=
                    (row['case'], row['docid'], arm, task, 'ok')):
                raise ValueError(f'Unresolved needle case {path}')
            score = score_result(row, result['text'])
            if score != result['score']:
                raise ValueError(f'Score mismatch {path}')
            exact, extra = identifier_set(row, result['text'])
            for stratum in ('all', position):
                stats[f'{task}/{arm}/{stratum}'].append(dict(docid=row['docid'], score=score,
                    exact=exact, extra=int(extra), length=int(result.get('finish_reason') == 'length')))
    if not positions:
        raise ValueError('No retrieval cases in this evaluation')
    results = {k: dict(standard=interval(v), exact_set=interval(v, 'exact'),
                        extraneous_identifiers=sum(r['extra'] for r in v),
                        length_terminated=sum(r['length'] for r in v)) for k, v in stats.items()}
    return dict(manifest_sha256=digest, needle_cases=len(positions), placement=dict(counts),
        actual_document_tokens={k: dict(min=min(v), max=max(v), mean=sum(v)/len(v)) for k, v in lengths.items()},
        evaluation=str(folder) if folder else None, results=results,
        definition='Position is the first byte of the answer divided by document bytes. Single values use thirds. Multiple and ambiguous placements remain separate. Exact set requires all and only the requested standalone seven-digit numbers or UUIDs after removing identifiers echoed from the question. Case, repetitions and order are ignored. The original RULER metric is unchanged.',
        uncertainty='95% whole-document percentile bootstrap intervals with 3000 draws. Empty strata have no estimate.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.manifest, args.folder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps(dict(cases=result['needle_cases'], strata=len(result['placement']),
                          scored_groups=len(result['results']))))


if __name__ == '__main__':
    main()
