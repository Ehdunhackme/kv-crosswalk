import argparse
import json
from pathlib import Path

import torch

from common import gpu_idle_for_us, write_json
from research.fast_runtime import FastTransfer
from research.runtime import Transfer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    gpu_idle_for_us()
    runner = Transfer(args.direction)
    runner.adapter(args.adapter)
    rows = [json.loads(line) for line in Path('.cache/research-v2/full-manifest.jsonl').open()]
    chosen = [max((r for r in rows if r['task'] == task), key=lambda r: r['lengths'][runner.target_name])
              for task in ('boolq', 'hotpot', 'quality', 'qasper')]
    results = []
    for row in chosen:
        runner.__class__ = Transfer
        expected = runner.mapped(row['doc']).cpu()
        runner.__class__ = FastTransfer
        actual = runner.mapped(row['doc']).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        results.append(dict(task=row['task'], case=row['case'], tokens=actual.shape[2], exact_match=True))
        write_json(args.out, results)
        print('RUNTIME CONTROL', row['task'], actual.shape[2], flush=True)


if __name__ == '__main__':
    main()
