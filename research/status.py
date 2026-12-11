"""Read saved case records without loading either model."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    errors = []
    for path in args.folder.glob('*/*/*.json'):
        row = json.loads(path.read_text())
        if row.get('status') == 'ok':
            groups[(row['task'], row['arm'])].append(row)
        elif row.get('status') == 'error':
            errors.append(dict(path=str(path), error=row['error']))
    for (task, arm), rows in sorted(groups.items()):
        print(json.dumps(dict(task=task, arm=arm, completed=len(rows),
                              partial_score=100 * statistics.mean(r['score'] for r in rows),
                              seconds_per_case=statistics.mean(r['seconds'] for r in rows),
                              length_terminated=sum(r.get('finish_reason') == 'length' for r in rows))))
    print(json.dumps(dict(errors=errors, note='Running-order partial scores; not final benchmark estimates.')))


if __name__ == '__main__':
    main()
