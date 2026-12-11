"""Recompute a contiguous initial stack of receiver layers on the full document."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from common import gpu_idle_for_us, write_json
from research.execution import ExecutionTransfer
from research.inference import native_prefix, decode, native_protocol
from research.metrics import score_result
from research.runtime import prefill


def initial_layers(model, ids, depth, chunk=1024):
    original = model.decoder.layers
    if not 0 < depth <= len(original):
        raise ValueError('Invalid native layer depth')
    try:
        model.decoder.layers = original[:depth]
        cache = prefill(model, ids, chunk=chunk)
    finally:
        model.decoder.layers = original
    return torch.stack([torch.stack((layer.keys[0].transpose(0, 1), layer.values[0].transpose(0, 1)))
                        for layer in cache.layers[:depth]])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--depths', type=int, nargs='+', default=[1, 4, 8, 16])
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    manifest = Path('.cache/research-v2/synthetic-dev/manifest.jsonl')
    rows = [json.loads(line) for line in manifest.open()]
    rows = sorted((row for row in rows if row['task'] == 'ruler_niah_single_3_4096'),
                  key=lambda row: row['case'])
    assert len(rows) == 16
    args.out.mkdir(parents=True, exist_ok=True)
    configuration = dict(direction=args.direction, depths=args.depths, cases=[row['case'] for row in rows],
                         adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
                         manifest_sha256=sha256(manifest.read_bytes()).hexdigest(), native_protocol=native_protocol(),
                         code_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in
                                      (Path(__file__), Path('research/execution.py'), Path('research/runtime.py'),
                                       Path('research/fast_runtime.py'), Path('research/token_features.py'))},
                         source_chunk=0, repair_chunk=1024, max_tokens=128,
                         use='Development diagnostic. Initial receiver layers are actually recomputed on every token; all deeper layers remain translated.')
    path = args.out / 'config.json'
    if path.exists() and json.loads(path.read_text()) != configuration:
        raise ValueError('Layer repair protocol changed')
    write_json(path, configuration)
    gpu_idle_for_us()
    runner = ExecutionTransfer(args.direction)
    runner.source_chunk = 0
    runner.adapter(args.adapter)
    ids = runner.th + runner.tt.encode(rows[0]['doc'], add_special_tokens=False)
    expected = native_prefix(runner.dst, runner.tt, runner.th, rows[0]['doc'])
    controls = {}
    for depth in args.depths:
        actual = initial_layers(runner.dst, ids, depth)
        torch.testing.assert_close(actual, expected[:depth], rtol=0, atol=0)
        controls[str(depth)] = dict(bitwise_native_cache=True, shape=list(actual.shape))
        del actual
    write_json(args.out / 'control.json', controls)
    del expected
    scores = defaultdict(list)
    for index, row in enumerate(rows):
        gpu_idle_for_us()
        destination = args.out / f'{index:03}.json'
        if destination.exists():
            record = json.loads(destination.read_text())
            if record['case'] != row['case']:
                raise ValueError('Layer repair case changed')
        else:
            torch.cuda.synchronize()
            began = time.perf_counter()
            mapped = runner.mapped(row['doc'])
            torch.cuda.synchronize()
            mapping_ms = 1000 * (time.perf_counter() - began)
            ids = runner.th + runner.tt.encode(row['doc'], add_special_tokens=False)
            record = dict(case=row['case'], mapping_ms=mapping_ms, arms={})
            for depth in [0, *args.depths]:
                torch.cuda.synchronize()
                began = time.perf_counter()
                prefix = mapped.clone() if depth else mapped
                if depth:
                    prefix[:depth] = initial_layers(runner.dst, ids, depth)
                torch.cuda.synchronize()
                repair_ms = 1000 * (time.perf_counter() - began)
                result = decode(runner.dst, runner.tt, runner.target_name, prefix, row['question'], 128)
                record['arms'][str(depth)] = dict(text=result['text'], score=score_result(row, result['text']),
                                                 repair_ms=repair_ms, finish_reason=result.get('finish_reason'))
                del prefix
            write_json(destination, record)
            del mapped
        for depth, result in record['arms'].items():
            scores[depth].append(result['score'])
        print('LAYER REPAIR', args.direction, index + 1, {k: v['score'] for k, v in record['arms'].items()}, flush=True)
    write_json(args.out / 'summary.json', {k: dict(n=len(v), score=sum(v) / len(v)) for k, v in scores.items()})


if __name__ == '__main__':
    main()
