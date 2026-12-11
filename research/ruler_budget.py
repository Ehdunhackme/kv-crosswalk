"""Give chat models room to answer while preserving the generator-budget protocol."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

from common import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-tokens', type=int, default=512)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    source = args.source
    if args.source.resolve() == args.out.resolve():
        source = args.source.with_name('manifest-generator-budget.jsonl')
        if not source.exists():
            shutil.copyfile(args.source, source)
    rows = [json.loads(line) for line in source.open()]
    if any(args.max_tokens < row['max_tokens'] for row in rows):
        raise ValueError('This protocol only expands generation budgets')
    old = [row['max_tokens'] for row in rows]
    changed = [dict(row, max_tokens=args.max_tokens) for row in rows]
    temporary = args.out.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row) + '\n' for row in changed))
    temporary.replace(args.out)
    record = dict(source=str(source), source_sha256=sha256(source.read_bytes()).hexdigest(),
                  manifest_sha256=sha256(args.out.read_bytes()).hexdigest(), cases=len(rows),
                  original_budgets=sorted(set(old)), chat_max_tokens=args.max_tokens,
                  changed_fields=['max_tokens'],
                  reason='Without the supplied assistant answer prefix, native chat answers can exhaust the original budget before listing their answers. Documents, questions, references and scoring are unchanged.')
    write_json(args.out.parent / 'generation-budget.json', record)
    configuration = args.out.parent / 'config.json'
    if configuration.exists():
        config = json.loads(configuration.read_text())
        config['generator_manifest_sha256'] = record['source_sha256']
        config['manifest_sha256'] = record['manifest_sha256']
        config['chat_max_tokens'] = args.max_tokens
        write_json(configuration, config)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
