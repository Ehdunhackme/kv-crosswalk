import json
from collections import Counter
from pathlib import Path

from speculative_encoding.models import load_tokenizer
from bench.data import candidates
from research.runtime import tokenize


def main():
    root = Path('.cache/research-v2')
    root.mkdir(exist_ok=True, parents=True)
    tokenizers = {name: load_tokenizer(name) for name in ('ministral3-8b', 'qwen3-14b')}
    cache = {}
    counts = Counter()
    maximum = Counter()
    path = root / 'full-manifest.jsonl'
    with path.with_suffix('.tmp').open('w') as output:
        for row in candidates():
            if row['docid'] not in cache:
                cache[row['docid']] = {name: len(tokenize(tok, row['doc'])[0]) for name, tok in tokenizers.items()}
            row['lengths'] = cache[row['docid']]
            output.write(json.dumps(row) + '\n')
            counts[row['task']] += 1
            maximum[row['task']] = max(maximum[row['task']], max(row['lengths'].values()))
    path.with_suffix('.tmp').replace(path)
    result = dict(counts=dict(counts), maximum_tokens=dict(maximum), unique_documents=len(cache))
    (root / 'coverage.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
