"""Separate key and value errors using full native caches on private development."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import torch

from common import gpu_idle_for_us, write_json
from research.execution import ExecutionTransfer
from research.inference import native_prefix, decode, native_protocol
from research.metrics import score_result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    manifest = Path('.cache/research-v2/synthetic-dev/manifest.jsonl')
    rows = [json.loads(line) for line in manifest.open()]
    rows = sorted((row for row in rows if row['task'] == 'ruler_niah_single_3_4096'),
                  key=lambda row: row['case'])
    assert len(rows) == 16
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(direction=args.direction, adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
                  manifest_sha256=sha256(manifest.read_bytes()).hexdigest(), cases=[r['case'] for r in rows],
                  native_protocol=native_protocol(), source_chunk=0,
                  code_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in
                               (Path(__file__), Path('research/runtime.py'), Path('research/fast_runtime.py'),
                                Path('research/execution.py'), Path('research/token_features.py'))},
                  use='Oracle diagnosis only: every replacement requires full receiver prefill.')
    path = args.out / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError('Oracle protocol changed')
    write_json(path, config)
    gpu_idle_for_us()
    runner = ExecutionTransfer(args.direction)
    runner.source_chunk = 0
    runner.adapter(args.adapter)
    scores = defaultdict(list)
    for index, row in enumerate(rows):
        path = args.out / f'{index:03}.json'
        if path.exists():
            record = json.loads(path.read_text())
            if record['case'] != row['case']:
                raise ValueError('Oracle case identity changed')
        else:
            gpu_idle_for_us()
            mapped = runner.mapped(row['doc'])
            native = native_prefix(runner.dst, runner.tt, runner.th, row['doc'])
            if native.shape != mapped.shape:
                raise ValueError('Native and mapped cache dimensions differ')
            error = []
            for layer in range(len(runner.dst.layers)):
                left = mapped[layer, :, len(runner.th):].float().flatten(1)
                right = native[layer, :, len(runner.th):].float().flatten(1)
                error.append(((left - right).norm(dim=1) / right.norm(dim=1).clamp_min(1e-12)).tolist())
            record = dict(case=row['case'], task=row['task'], per_layer_relative_kv_error=error, arms={})
            for label in ('mapped', 'native-keys', 'native-values', 'native'):
                prefix = native if label == 'native' else mapped
                if label in ('native-keys', 'native-values'):
                    prefix = mapped.clone()
                    stream = 0 if label == 'native-keys' else 1
                    prefix[:, stream] = native[:, stream]
                result = decode(runner.dst, runner.tt, runner.target_name, prefix, row['question'], 128)
                record['arms'][label] = dict(text=result['text'], score=score_result(row, result['text']),
                                             finish_reason=result.get('finish_reason'))
                del prefix
            write_json(path, record)
            del mapped, native
        for label, result in record['arms'].items():
            scores[label].append(result['score'])
        print('ORACLE', args.direction, index + 1, {k: v['score'] for k, v in record['arms'].items()}, flush=True)
    write_json(args.out / 'summary.json', {k: dict(n=len(v), score=sum(v) / len(v)) for k, v in scores.items()})


if __name__ == '__main__':
    main()
