"""Time the same public inputs used for quality, including the longest documents."""

from collections import defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import random
import statistics

import numpy as np
import torch

from common import gpu_idle_for_us, write_json
from research.execution import ExecutionTransfer
from research.inference import native_protocol
from research.segment_runtime import SegmentTransfer
from research.timing import measure


def cases(manifest):
    by_task = defaultdict(dict)
    for line in manifest.open():
        row = json.loads(line)
        by_task[row['task']].setdefault(row['docid'], row)
    selected = []
    for task in ('boolq', 'hotpot', 'quality', 'qasper'):
        ordered = sorted(by_task[task].values(), key=lambda r: (r['lengths']['qwen3-14b'], r['docid']))
        if len(ordered) < 18:
            raise ValueError(f'Too few distinct documents in {task}')
        indices = [round(j * (len(ordered)-1) / 15) for j in range(16)]
        measured = [ordered[j] for j in indices]
        targets = {r['docid'] for r in measured}
        warmup = [r for r in ordered if r['docid'] not in targets][:2]
        random.Random(20261212).shuffle(measured)
        selected.extend((task, i, row) for i, row in enumerate(warmup + measured, start=-2))
    return selected


def summarize(records):
    result = {}
    for task in ('boolq', 'hotpot', 'quality', 'qasper'):
        rows = [r for r in records if r['task'] == task]
        if len(rows) != 16 or len({r['docid'] for r in rows}) != 16:
            raise ValueError('Incomplete public timing grid')
        native = np.array([r['arms']['target']['total_ms'] for r in rows])
        mapped = np.array([r['arms']['transfer']['total_ms'] for r in rows])
        cached = np.array([r['arms']['transfer']['handoff_ms'] for r in rows])
        if not all(np.isfinite(v).all() and (v > 0).all() for v in (native, mapped, cached)):
            raise ValueError('Invalid measured durations')
        indices = np.random.default_rng(20261212).integers(0, len(rows), (3000, len(rows)))
        def ratio(cost):
            values = native / cost
            lo, hi = np.percentile(np.median(values[indices], axis=1), [2.5, 97.5])
            return dict(median=float(np.median(values)), lo=float(lo), hi=float(hi))
        result[task] = dict(n=len(rows), native_ms=statistics.median(native.tolist()),
            mapped_ms=statistics.median(mapped.tolist()), cached_ms=statistics.median(cached.tolist()),
            full_speedup=ratio(mapped), cached_speedup=ratio(cached))
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', required=True, choices=('forward','reverse'))
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--backend', required=True, choices=('segments','cumsum'))
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    manifest = Path('.cache/research-v2/full-manifest.jsonl')
    samples = cases(manifest)
    tracked = [Path('research') / (s + '.py') for s in ('workload_timing','timing','runtime',
               'execution','fast_runtime','segment_runtime','token_features','inference')]
    config = dict(direction=args.direction, backend=args.backend, source_chunk=0, matmul_precision='high',
        adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(), native_protocol=native_protocol(),
        manifest_sha256=sha256(manifest.read_bytes()).hexdigest(), device=torch.cuda.get_device_name(),
        code_sha256={str(p):sha256(p.read_bytes()).hexdigest() for p in tracked},
        sample=[(t,i,r['case']) for t,i,r in samples],
        scope='16 distinct documents per task at equally spaced quantiles of Qwen token length, endpoints included. First available question per document. Two separate warmups per task. Same questions and documents for both directions. Single GPU, batch one, no network. Ratios use paired medians and descriptive 95% bootstrap intervals across the selected documents.')
    config['sample'] = [list(r) for r in config['sample']]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Public workload timing configuration changed')
    write_json(path, config)
    gpu_idle_for_us()
    runner = (SegmentTransfer if args.backend == 'segments' else ExecutionTransfer)(args.direction)
    runner.source_chunk = 0
    runner.adapter(args.adapter)
    trials = []
    for task, i, row in samples:
        gpu_idle_for_us()
        path = args.out / f'{task}-{i:02}.json'
        if i >= 0 and path.exists():
            record = json.loads(path.read_text())
            if (record['case'],record['docid']) != (row['case'],row['docid']):
                raise ValueError('Workload identity changed')
        else:
            order = ['target', 'transfer', 'source']
            random.Random(f'20261212-{task}-{i}').shuffle(order)
            record = dict(task=task, case=row['case'], docid=row['docid'], lengths=row['lengths'],
                          order=order, arms=measure(runner,row,order))
            if i >= 0:
                write_json(path, record)
        if i >= 0:
            trials.append(record)
        if i == 15:
            print('TIMED', args.direction, task, flush=True)
    write_json(args.out / 'summary.json', summarize(trials))
    write_json(args.out / 'trials.json', trials)


if __name__ == '__main__':
    main()
