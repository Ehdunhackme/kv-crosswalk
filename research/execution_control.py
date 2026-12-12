"""Measure numerical and answer changes from execution-only optimizations."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import torch
from speculative_encoding import prompts
from speculative_encoding.encode import cache_from_prefix

from bench.scoring import score
from common import gpu_idle_for_us, write_json
from research.execution import ExecutionTransfer
from research.train import balanced


SETTINGS = [('chunk-highest', 1024, 'highest'), ('chunk-high', 1024, 'high'),
            ('full-highest', 0, 'highest'), ('full-high', 0, 'high')]


def logits(runner, row):
    prefix = runner.mapped(row['doc'])
    query = prompts.render_question(runner.tt, row['question'], model=runner.target_name,
                                    metric='free', max_tokens=128, sampling={'temperature': 0.0})
    ids = torch.tensor(query.after_ids, device=runner.dst.device)
    pos = torch.arange(prefix.shape[2], prefix.shape[2] + len(ids), device=ids.device)
    hidden = runner.dst.forward(ids, pos, cache_from_prefix(runner.dst, prefix))
    return runner.dst.logits(hidden[-1:]).float().cpu()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--start', type=int, default=32)
    parser.add_argument('--count', type=int, default=64)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(direction=args.direction, adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
                  start=args.start, count=args.count, settings=SETTINGS,
                  data_sha256=sha256(Path('.cache/research-v2/dev.jsonl').read_bytes()).hexdigest(),
                  code_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in
                               (Path(__file__), Path('research/runtime.py'), Path('research/fast_runtime.py'), Path('research/execution.py'), Path('research/token_features.py'), Path('research/train.py'))})
    config = json.loads(json.dumps(config))
    if (args.out / 'config.json').exists() and json.loads((args.out / 'config.json').read_text()) != config:
        raise ValueError('Changed execution-control configuration')
    write_json(args.out / 'config.json', config)
    gpu_idle_for_us()
    runner = ExecutionTransfer(args.direction)
    runner.adapter(args.adapter)
    dev = balanced([json.loads(line) for line in Path('.cache/research-v2/dev.jsonl').open()])
    dev = dev[args.start:args.start + args.count]
    summary = defaultdict(list)
    for label, chunk, precision in SETTINGS:
        runner.source_chunk = chunk
        torch.set_float32_matmul_precision(precision)
        for index, row in enumerate(dev):
            gpu_idle_for_us()
            path = args.out / f'{label}-{index:03}.json'
            if path.exists():
                record = json.loads(path.read_text())
            else:
                answer = runner.generate(row, max_tokens=128)
                task = 'quality' if row['origin'] == 'quality-train' else 'hotpot'
                record = dict(docid=row['docid'], origin=row['origin'], text=answer['text'],
                              score=score(task, answer['text'], [row['answer']]), settings=label)
                write_json(path, record)
            summary[f'{label}/{row["origin"]}'].append(record['score'])
        print('EXECUTION ANSWERS', label, flush=True)
    rows = [json.loads(line) for line in Path('.cache/research-v2/full-manifest.jsonl').open()]
    controls = []
    for task in ('boolq', 'hotpot', 'quality', 'qasper'):
        row = max((r for r in rows if r['task'] == task), key=lambda r: r['lengths'][runner.target_name])
        reference = None
        for label, chunk, precision in SETTINGS:
            gpu_idle_for_us()
            runner.source_chunk = chunk
            torch.set_float32_matmul_precision(precision)
            result = logits(runner, row)
            if not torch.isfinite(result).all():
                raise ValueError('Nonfinite logits under execution optimization')
            if reference is None:
                reference = result
            kl = torch.nn.functional.kl_div(result.log_softmax(-1), reference.softmax(-1), reduction='batchmean')
            controls.append(dict(task=task, case=row['case'], settings=label,
                                 tokens=row['lengths'][runner.target_name], kl=max(0., float(kl)),
                                 relative_error=float((result - reference).norm() / reference.norm()),
                                 same_first_token=bool(result.argmax() == reference.argmax())))
        print('EXECUTION LONG CONTROL', task, flush=True)
    write_json(args.out / 'long-control.json', controls)
    write_json(args.out / 'summary.json', {key: dict(n=len(values), score=sum(values) / len(values))
                                         for key, values in summary.items()})


if __name__ == '__main__':
    main()
