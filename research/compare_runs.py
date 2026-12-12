"""Audit matched evaluation runs and estimate paired method differences."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from common import write_json
from research.report import audit, interval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cluster', choices=('docid', 'article'), default='docid')
    args = parser.parse_args()
    reports = {name: audit(folder, args.manifest) for name, folder in
               (('candidate', args.candidate), ('reference', args.reference))}
    if not all(report['complete'] for report in reports.values()):
        raise ValueError('Both runs must resolve every declared case')
    left, right = (reports[name]['config'] for name in ('candidate', 'reference'))
    for key in ('direction', 'manifest_sha256', 'tasks', 'arms', 'limit', 'max_tokens', 'native_protocol'):
        if left[key] != right[key]:
            raise ValueError(f'Comparison protocols differ: {key}')
    if 'transfer' not in left['arms']:
        raise ValueError('Comparison requires a transferred-cache arm')
    rows = [json.loads(line) for line in args.manifest.open()]
    rows = [r for r in rows if r['task'] in left['tasks']]
    rows.sort(key=lambda r: (left['tasks'].index(r['task']), r['docid'], r['case']))
    if left['limit']:
        rows = rows[:left['limit']]
    estimates = {}
    pair_records = []
    native_text_differences = Counter()
    for task in left['tasks']:
        task_pairs = []
        candidate_scores, reference_scores = [], []
        for row in (r for r in rows if r['task'] == task):
            cluster = row[args.cluster]
            filename = sha256(row['case'].encode()).hexdigest() + '.json'
            outputs = []
            for folder in (args.candidate, args.reference):
                outputs.append(json.loads((folder / task / 'transfer' / filename).read_text()))
            a, b = outputs
            task_pairs.append(dict(docid=cluster, score=a['score'] - b['score']))
            candidate_scores.append(dict(docid=cluster, score=a['score']))
            reference_scores.append(dict(docid=cluster, score=b['score']))
            pair_records.append(dict(task=task, case=row['case'], cluster=cluster,
                candidate_score=a['score'], reference_score=b['score'],
                candidate_finish=a.get('finish_reason'), reference_finish=b.get('finish_reason')))
            for arm in (name for name in left['arms'] if name != 'transfer'):
                native = [json.loads((folder / task / arm / filename).read_text())
                          for folder in (args.candidate, args.reference)]
                if native[0]['text'] != native[1]['text']:
                    native_text_differences[f'{task}/{arm}'] += 1
                if native[0]['score'] != native[1]['score']:
                    raise ValueError(f'Native control scores differ on {task}/{arm}/{row["case"]}; use a shared native reference')
        estimates[task] = dict(candidate=interval(candidate_scores), reference=interval(reference_scores),
                               paired_difference=interval(task_pairs))
    pair_path = args.out.with_suffix('.pairs.jsonl')
    pair_path.parent.mkdir(parents=True, exist_ok=True)
    pair_path.write_text(''.join(json.dumps(r) + '\n' for r in pair_records))
    write_json(args.out, dict(complete=True, direction=left['direction'], tasks=estimates,
        candidate=str(args.candidate), reference=str(args.reference),
        candidate_config=left, reference_config=right,
        candidate_backend=reports['candidate']['backend'], reference_backend=reports['reference']['backend'],
        native_text_differences=dict(native_text_differences),
        native_control_note='All per-case native scores agree. Text differences, including formatting, are counted separately; identical protocol does not assert bitwise deterministic generation.',
        manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest(),
        pairs_sha256=sha256(pair_path.read_bytes()).hexdigest(),
        uncertainty=f'95% percentile intervals, 3000 paired whole-{args.cluster} resamples; questions weighted equally. One fitted seed; not retraining uncertainty.'))
    print(json.dumps({task: values['paired_difference'] for task, values in estimates.items()}, indent=2))


if __name__ == '__main__':
    main()
