import json
from hashlib import sha256
from pathlib import Path
import re
import unicodedata

from common import write_json


def fingerprint(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return sha256(re.sub(r'\s+', ' ', text).strip().encode()).hexdigest()


def main():
    root = Path('.cache/research-v2')
    names = ('train', 'dev', 'full-manifest')
    rows = {name: [json.loads(line) for line in (root / (name + '.jsonl')).open()] for name in names}
    documents = {name: {fingerprint(row['doc']) for row in values} for name, values in rows.items()}
    pairs = (('train', 'dev'), ('train', 'full-manifest'), ('dev', 'full-manifest'))
    overlap = {'/'.join(pair): len(documents[pair[0]] & documents[pair[1]]) for pair in pairs}
    result = dict(normalization='NFKC, casefold, collapsed whitespace', normalized_document_overlap=overlap,
                  article_overlap=len({r['article'] for r in rows['train']} & {r['article'] for r in rows['dev']}),
                  sha256={name: sha256((root / (name + '.jsonl')).read_bytes()).hexdigest() for name in names},
                  scope='Full-document overlap; cannot rule out pretraining contamination or partial passages.')
    write_json(root / 'overlap.json', result)
    print(json.dumps(result, indent=2))
    if any(overlap.values()) or result['article_overlap']:
        raise ValueError('Training/development/evaluation overlap must be resolved')


if __name__ == '__main__':
    main()
