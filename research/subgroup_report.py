"""Task-stratified comparisons after every primary evaluation case is audited."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from common import write_json
from research.report import audit, interval


def summarize(folder, manifest, subgroup_path):
    checked = audit(folder, manifest)
    if not checked['complete']:
        raise ValueError('Finish the primary evaluation before subgroup analysis')
    metadata = json.loads(subgroup_path.with_suffix('.config.json').read_text())
    if metadata['manifest_sha256'] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError('Subgroup manifest changed')
    if metadata['sidecar_sha256'] != sha256(subgroup_path.read_bytes()).hexdigest():
        raise ValueError('Subgroup definitions changed')
    definitions = {(r['task'], r['case']): r['groups'] for r in
                   (json.loads(line) for line in subgroup_path.open())}
    arms = checked['config']['arms']
    target = 'qwen3-14b' if checked['config']['direction'] == 'forward' else 'ministral3-8b'
    values = defaultdict(lambda: defaultdict(list))
    for line in manifest.open():
        row = json.loads(line)
        groups = dict(definitions[(row['task'], row['case'])])
        length = row['lengths'][target]
        groups['receiver_length'] = ('≤2k' if length <= 2048 else '2k–4k' if length <= 4096
                                     else '4k–8k' if length <= 8192 else '>8k')
        records = {arm: json.loads((folder / row['task'] / arm /
                                   (sha256(row['case'].encode()).hexdigest() + '.json')).read_text()) for arm in arms}
        for dimension, group in groups.items():
            key = f'{row["task"]}/{dimension}/{group}'
            for arm, record in records.items():
                values[key][arm].append(record)
            if 'transfer' in records and 'target' in records:
                values[key]['paired_gap'].append(dict(docid=row['docid'],
                    score=records['transfer']['score'] - records['target']['score']))
    return dict(config=checked['config'], backend=checked['backend'], definitions=metadata,
                groups={key: {arm: interval(rows) for arm, rows in block.items()} for key, block in values.items()},
                uncertainty=checked['uncertainty'],
                note='Length strata stay within each task; task composition is not treated as a length effect.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--forward', type=Path, required=True)
    parser.add_argument('--reverse', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('.cache/research-v2/full-manifest.jsonl'))
    parser.add_argument('--subgroups', type=Path, default=Path('.cache/research-v2/subgroups.jsonl'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, {direction: summarize(getattr(args, direction), args.manifest, args.subgroups)
                         for direction in ('forward', 'reverse')})


if __name__ == '__main__':
    main()
