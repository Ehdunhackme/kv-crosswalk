"""Broaden generated-answer development across all held-out article groups."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from speculative_encoding.models import load_tokenizer
from common import write_json


def order(value):
    return sha256(('natural-development-20261215:' + value).encode()).hexdigest()


def main():
    source = Path('.cache/research-v2/dev.jsonl')
    rows = [json.loads(line) for line in source.open()]
    selected = []
    for origin, limit in [('squad-train', 256), ('quality-train', None)]:
        articles = defaultdict(list)
        for row in rows:
            if row['origin'] == origin:
                articles[row['article']].append(row)
        groups = [sorted(articles[name], key=lambda r: order(r['docid'] + r['question']))
                  for name in sorted(articles, key=order)]
        chosen = []
        for index in range(max(map(len, groups))):
            for group in groups:
                if index < len(group):
                    chosen.append(group[index])
        selected.extend(chosen[:limit] if limit is not None else chosen)
    tokenizers = {name: load_tokenizer(name) for name in ('ministral3-8b', 'qwen3-14b')}
    records = []
    for row in selected:
        task = 'quality' if row['origin'] == 'quality-train' else 'squad-development'
        identity = sha256(json.dumps([row['origin'], row['docid'], row['question'], row['answer']]).encode()).hexdigest()
        records.append(dict(task=task, case=identity, docid=row['docid'], article=row['article'],
                            origin=row['origin'], doc=row['doc'], question=row['question'], refs=[row['answer']],
                            lengths={name: len(tok.encode(row['doc'], add_special_tokens=False)) for name, tok in tokenizers.items()},
                            max_tokens=128))
    destination = source.parent / 'natural-development.jsonl'
    content = ''.join(json.dumps(row) + '\n' for row in records)
    if destination.exists() and destination.read_text() != content:
        raise ValueError('Natural development selection changed')
    destination.write_text(content)
    counts = {origin: dict(questions=sum(r['origin'] == origin for r in records),
                          articles=len({r['article'] for r in records if r['origin'] == origin}),
                          documents=len({r['docid'] for r in records if r['origin'] == origin}))
              for origin in {r['origin'] for r in records}}
    write_json(destination.with_suffix('.config.json'), dict(source_sha256=sha256(source.read_bytes()).hexdigest(),
               manifest_sha256=sha256(destination.read_bytes()).hexdigest(), counts=counts,
               selection='Hash-ordered round-robin over held-out articles; 256 SQuAD questions and every held-out QuALITY training question.',
               use='Broader method-selection development. Some examples overlap earlier private checks; not a new public test split.'))
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
