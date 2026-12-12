"""Compare direct group means with prefix-sum pooling on answers and latency."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

import torch

from bench.data import extend
from bench.scoring import score
from common import gpu_idle_for_us, write_json
from research.execution_control import logits
from research.segment_runtime import SegmentTransfer
from research.timing import measure
from research.train import balanced


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    args.out.mkdir(parents=True, exist_ok=True)
    dev_path = Path('.cache/research-v2/dev.jsonl')
    tracked = [Path('research') / (name + '.py') for name in ('segment_control', 'segment_runtime', 'runtime',
               'execution', 'fast_runtime', 'token_features', 'execution_control', 'timing')]
    config = dict(direction=args.direction, adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
                  data_sha256=sha256(dev_path.read_bytes()).hexdigest(),
                  code_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in tracked},
                  source_chunk=0, matmul_precision='high', start=32, count=64,
                  timing_cases=4, lengths=[4096, 16384], warmups_per_length=2,
                  note='Same group means in real arithmetic; floating-point reductions differ. Diagnostic timing includes both models resident and excludes network transport.')
    path = args.out / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Segment comparison configuration changed')
    write_json(path, config)
    gpu_idle_for_us()
    runner = SegmentTransfer(args.direction)
    runner.source_chunk = 0
    runner.adapter(args.adapter)
    all_dev = [json.loads(line) for line in dev_path.open()]
    dev = balanced(all_dev)[32:96]
    answers = defaultdict(list)
    for label, enabled in [('cumsum', False), ('segments', True)]:
        runner.segment_enabled = enabled
        for index, row in enumerate(dev):
            gpu_idle_for_us()
            path = args.out / f'{label}-{index:03}.json'
            if path.exists():
                record = json.loads(path.read_text())
            else:
                result = runner.generate(row, max_tokens=128)
                task = 'quality' if row['origin'] == 'quality-train' else 'hotpot'
                record = dict(docid=row['docid'], origin=row['origin'], text=result['text'],
                              score=score(task, result['text'], [row['answer']]),
                              finish_reason=result.get('finish_reason'))
                write_json(path, record)
            answers[label + '/' + row['origin']].append(record['score'])
        print('SEGMENT ANSWERS', label, flush=True)
    write_json(args.out / 'summary.json', {k: dict(n=len(v), score=sum(v) / len(v)) for k, v in answers.items()})
    public = [json.loads(line) for line in Path('.cache/research-v2/full-manifest.jsonl').open()]
    controls = []
    for task in ('boolq', 'hotpot', 'quality', 'qasper'):
        row = max((r for r in public if r['task'] == task), key=lambda r: r['lengths'][runner.target_name])
        runner.segment_enabled = False
        reference = logits(runner, row)
        runner.segment_enabled = True
        actual = logits(runner, row)
        if not torch.isfinite(actual).all():
            raise ValueError('Nonfinite segment-control logits')
        kl = torch.nn.functional.kl_div(actual.log_softmax(-1), reference.softmax(-1), reduction='batchmean')
        controls.append(dict(task=task, case=row['case'], tokens=row['lengths'][runner.target_name],
                             relative_error=float((actual-reference).norm() / reference.norm()),
                             kl=max(0., float(kl)), same_first_token=bool(actual.argmax() == reference.argmax())))
    write_json(args.out / 'long-control.json', controls)
    short = [row for row in all_dev if len(runner.tt.encode(row['doc'], add_special_tokens=False)) < 140][:6]
    words, seen = [], set()
    for line in Path('.cache/research-v2/train.jsonl').open():
        row = json.loads(line)
        if row['docid'] not in seen:
            words.extend(row['doc'].split())
            seen.add(row['docid'])
        if len(words) > 16384 * 3:
            break
    trials = []
    for length in (4096, 16384):
        for index, original in enumerate(short):
            row = dict(original, doc=extend(original, words, length, index % 3, runner.tt))
            path = args.out / f'timing-{length}-{index:03}.json'
            if index >= 2 and path.exists():
                trials.append(json.loads(path.read_text()))
                continue
            order = [('cumsum', False), ('segments', True)]
            random.Random(20261212 + length + index).shuffle(order)
            record = dict(length=length, case=row['docid'], backends={})
            for label, enabled in order:
                gpu_idle_for_us()
                runner.segment_enabled = enabled
                record['backends'][label] = measure(runner, row, ['transfer', 'target'])
            if index >= 2:
                write_json(path, record)
                trials.append(record)
        print('SEGMENT TIMED', length, flush=True)
    write_json(args.out / 'trials.json', trials)


if __name__ == '__main__':
    main()
