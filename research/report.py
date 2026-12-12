"""Audit every expected result before computing full-split estimates."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from common import write_json
from research.metrics import score_result


def interval(rows, value='score', seed=20261212):
    groups = defaultdict(list)
    for row in rows:
        groups[row['docid']].append(row[value])
    sums = np.array([sum(values) for values in groups.values()])
    counts = np.array([len(values) for values in groups.values()])
    if not len(counts):
        return None
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, 3000, 100):
        indices = rng.integers(0, len(counts), (min(100, 3000 - start), len(counts)))
        samples.extend((sums[indices].sum(1) / counts[indices].sum(1)).tolist())
    lower, upper = np.percentile(samples, [2.5, 97.5])
    return dict(n=int(counts.sum()), documents=len(counts), score=100 * float(sums.sum() / counts.sum()),
                lo=100 * float(lower), hi=100 * float(upper))


def audit(folder, manifest):
    config = json.loads((folder / 'config.json').read_text())
    backend_path = folder / 'backend-spec.json'
    backend = json.loads(backend_path.read_text()) if backend_path.exists() else None
    if backend is not None:
        if backend['adapter_sha256'] != config['adapter_sha256'] or backend['operation'] != 'evaluate':
            raise ValueError('Execution backend specification does not match the evaluation')
    if config['manifest_sha256'] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError('Manifest hash mismatch')
    rows = [json.loads(line) for line in manifest.open()]
    rows = [r for r in rows if r['task'] in config['tasks']]
    rows.sort(key=lambda r: (config['tasks'].index(r['task']), r['docid'], r['case']))
    if config['limit']:
        rows = rows[:config['limit']]
    found = defaultdict(dict)
    coverage = Counter()
    for row in rows:
        for arm in config['arms']:
            path = folder / row['task'] / arm / (sha256(row['case'].encode()).hexdigest() + '.json')
            if not path.exists():
                coverage['missing'] += 1
                continue
            result = json.loads(path.read_text())
            if (result['case'], result['docid'], result['task'], result['arm']) != (
                    row['case'], row['docid'], row['task'], arm):
                raise ValueError(f'Result identity mismatch: {path}')
            if result['status'] != 'ok':
                coverage['error'] += 1
                continue
            actual = score_result(row, result['text'])
            if abs(actual - result['score']) > 1e-12:
                raise ValueError(f'Score does not reproduce: {path}')
            coverage['ok'] += 1
            found[(row['task'], arm)][row['case']] = result
    stats = {}
    for task in config['tasks']:
        block = {arm: interval(list(found[(task, arm)].values())) for arm in config['arms']}
        if 'transfer' in config['arms'] and 'target' in config['arms']:
            left, right = found[(task, 'transfer')], found[(task, 'target')]
            pairs = [dict(docid=row['docid'], score=row['score'] - right[case]['score'])
                     for case, row in left.items() if case in right]
            block['paired_gap'] = interval(pairs)
        block['expected_questions'] = sum(row['task'] == task for row in rows)
        block['length_terminated'] = {arm: sum(r.get('finish_reason') == 'length' for r in found[(task, arm)].values())
                                      for arm in config['arms']}
        stats[task] = block
    return dict(config=config, backend=backend, coverage=dict(coverage), expected=len(rows) * len(config['arms']),
                complete=coverage['ok'] == len(rows) * len(config['arms']), tasks=stats,
                uncertainty='95% percentile intervals; 3000 whole-document bootstrap resamples; questions weighted equally')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--forward', type=Path, required=True)
    parser.add_argument('--reverse', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('.cache/research-v2/full-manifest.jsonl'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    result = {direction: audit(getattr(args, direction), args.manifest) for direction in ('forward', 'reverse')}
    write_json(args.out, result)
    print(json.dumps({direction: value['coverage'] for direction, value in result.items()}, indent=2))
    if not args.allow_partial and not all(row['complete'] for row in result.values()):
        raise ValueError('Evaluation incomplete; no full-split claim can be made')


if __name__ == '__main__':
    main()
