"""Find exact normalized-word passages shared with fitting or development data."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from common import write_json


def words(text):
    return re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())


def fingerprint(tokens):
    return sha256('\0'.join(tokens).encode()).digest()[:16]


def main():
    root = Path('.cache/research-v2')
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, default=root / 'full-manifest.jsonl')
    parser.add_argument('--out', type=Path, default=root / 'passage-overlap.json')
    args = parser.parse_args()
    paths = [root / 'train.jsonl', root / 'dev.jsonl', args.manifest]
    source, index = [], defaultdict(list)
    seen = set()
    for path, split in zip(paths[:2], ('train', 'development')):
        for line in path.open():
            row = json.loads(line)
            if row['docid'] in seen:
                continue
            seen.add(row['docid'])
            tokens = words(row['doc'])
            if len(tokens) < 32:
                continue
            identity = len(source)
            source.append(dict(docid=row['docid'], article=row['article'], origin=row['origin'],
                               split=split, tokens=tokens))
            for start in range(0, len(tokens) - 15, 16):
                index[fingerprint(tokens[start:start + 16])].append((identity, start))
    print('INDEXED', len(source), 'documents;', len(index), 'anchors', flush=True)
    witnesses, checked = [], {}
    counts = Counter()
    for line in paths[2].open():
        row = json.loads(line)
        if row['docid'] not in checked:
            tokens = words(row['doc'])
            matched = set()
            roles = set()
            for position in range(len(tokens) - 15):
                anchor = tokens[position:position + 16]
                for identity, start in index.get(fingerprint(anchor), ()):
                    if identity in matched:
                        continue
                    candidate = source[identity]
                    other = candidate['tokens']
                    if anchor != other[start:start + 16]:
                        continue
                    left = 0
                    while position > left and start > left and tokens[position - left - 1] == other[start - left - 1]:
                        left += 1
                    right = 16
                    while position + right < len(tokens) and start + right < len(other) and tokens[position + right] == other[start + right]:
                        right += 1
                    if left + right < 32:
                        continue
                    matched.add(identity)
                    roles.add(candidate['split'])
                    witnesses.append(dict(evaluation_docid=row['docid'], source_docid=candidate['docid'],
                        source_article=candidate['article'], source_split=candidate['split'],
                        source_origin=candidate['origin'], words=left + right,
                        source_range=[start - left, start + right], evaluation_range=[position - left, position + right],
                        entire_source_document=start - left == 0 and start + right == len(other)))
            checked[row['docid']] = sorted(roles)
            counts[f'{row["task"]}/documents'] += 1
            for role in roles:
                counts[f'{row["task"]}/{role}_shared_documents'] += 1
            if len(checked) % 1000 == 0:
                print('SCANNED', len(checked), 'evaluation documents', flush=True)
        counts[f'{row["task"]}/questions'] += 1
        for role in checked[row['docid']]:
            counts[f'{row["task"]}/{role}_shared_questions'] += 1
    write_json(args.out, dict(
        inputs={str(path): sha256(path.read_bytes()).hexdigest() for path in paths},
        method='Exact matches of at least 32 NFKC/casefolded word tokens; 16-word source anchors every 16 positions; every evaluation offset checked; hash hits verified by token equality.',
        limitations='Shared wording may be boilerplate. This is a diagnostic, not an automatic leakage label. Shorter matches, paraphrases and model pretraining are not covered.',
        counts=dict(counts), witnesses=witnesses, evaluation_documents=checked))
    print(json.dumps(dict(counts), indent=2), flush=True)


if __name__ == '__main__':
    main()
