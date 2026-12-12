"""Count receiver tokens forced to share identical aligned source features."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from speculative_encoding.models import load_tokenizer

from common import write_json
from research.runtime import group_rows, tokenize
from research.token_features import overlap_rows


def collided_rows(signatures, token_ids):
    groups = defaultdict(list)
    for index, (signature, token) in enumerate(zip(signatures, token_ids, strict=True)):
        groups[signature].append((index, token))
    return {index for entries in groups.values() if len({token for _, token in entries}) > 1
            for index, _ in entries}


def needle_rows(row, target):
    text = row['doc'].encode()
    spans = []
    for answer in row['refs']:
        value = answer.encode()
        start = text.find(value)
        if start < 0:
            raise ValueError('Synthetic retrieval reference is absent from its document')
        while start >= 0:
            spans.append((start, start + len(value)))
            start = text.find(value, start + len(value))
    return {index for index, (start, end) in enumerate(target)
            if any(start < right and left < end for left, right in spans)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    names = ('ministral3-8b', 'qwen3-14b')
    tokenizers = {name: load_tokenizer(name) for name in names}
    counters = defaultdict(Counter)
    seen = set()
    for line in args.manifest.open():
        row = json.loads(line)
        task = row.get('task', row.get('origin'))
        if (task, row['docid']) in seen:
            continue
        seen.add((task, row['docid']))
        tokenized = {name: tokenize(tok, row['doc']) for name, tok in tokenizers.items()}
        for direction, source_name, target_name in (('forward', *names), ('reverse', *names[::-1])):
            source_ids, source = tokenized[source_name]
            target_ids, target = tokenized[target_name]
            starts, stops = group_rows(source, target, 'cpu')
            group_signatures = list(zip(starts.tolist(), stops.tolist()))
            indices, weights, offsets = overlap_rows(source, target)
            ends = offsets[1:] + [len(indices)]
            overlap_signatures = [(tuple(indices[a:b]), tuple(weights[a:b])) for a, b in zip(offsets, ends)]
            group_collisions = collided_rows(group_signatures, target_ids)
            overlap_collisions = collided_rows(overlap_signatures, target_ids)
            block = counters[f'{direction}/{task}']
            block.update(documents=1, source_tokens=len(source_ids), target_tokens=len(target_ids),
                         group_different_token_collisions=len(group_collisions),
                         overlap_different_token_collisions=len(overlap_collisions))
            if task.startswith('ruler_niah'):
                needles = needle_rows(row, target)
                block.update(needle_tokens=len(needles), group_needle_collisions=len(needles & group_collisions),
                             overlap_needle_collisions=len(needles & overlap_collisions),
                             needle_documents_with_group_collisions=int(bool(needles & group_collisions)),
                             needle_documents_with_overlap_collisions=int(bool(needles & overlap_collisions)))
    write_json(args.out, dict(manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest(),
               counts={key: dict(value) for key, value in counters.items()},
               interpretation='Counts receiver rows with different token IDs but identical source-alignment weights. This proves an input collision, not a measured downstream error or a native-KV reconstruction error. Documents are deduplicated within each task.'))
    print(json.dumps({key: dict(documents=value['documents'],
                               group_percent=100 * value['group_different_token_collisions'] / value['target_tokens'],
                               overlap_percent=100 * value['overlap_different_token_collisions'] / value['target_tokens'],
                               needle_group_percent=100 * value['group_needle_collisions'] / value['needle_tokens'] if value['needle_tokens'] else None,
                               needle_overlap_percent=100 * value['overlap_needle_collisions'] / value['needle_tokens'] if value['needle_tokens'] else None,
                               needle_documents_with_group_collisions=value['needle_documents_with_group_collisions'])
                      for key, value in counters.items()}, indent=2))


if __name__ == '__main__':
    main()
