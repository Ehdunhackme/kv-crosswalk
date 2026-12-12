"""Fit a disclosed adaptation of OneTriangle's public training description."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from common import write_json
from research import train


class UncenteredRidge:
    def __init__(self, streams, width, target_width, device):
        # Double accumulation keeps the fixed 0.01 regularizer meaningful when
        # feature scales differ. Exported maps and inference remain FP32.
        self.gram = torch.zeros(streams, width, width, device=device, dtype=torch.float64)
        self.cross = torch.zeros(streams, width, target_width, device=device, dtype=torch.float64)

    def add(self, x, y, weight=1):
        x, y = x.double(), y.double()
        self.gram.baddbmm_(x.transpose(1, 2), x, alpha=weight)
        self.cross.baddbmm_(x.transpose(1, 2), y, alpha=weight)

    def solve(self):
        matrix = self.gram.clone()
        matrix.diagonal(dim1=-2, dim2=-1).add_(0.01)
        weights = torch.linalg.solve(matrix, self.cross).float()
        if not torch.isfinite(weights).all():
            raise ValueError('Nonfinite uncentered ridge solution')
        return weights, weights.new_zeros(weights.shape[0], 1, weights.shape[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--run', default='described-reference-01')
    parser.add_argument('--steps', type=int, default=384)
    args = parser.parse_args()
    root = Path('results/research-v2') / args.run / args.direction
    root.mkdir(parents=True, exist_ok=True)
    tracked = [Path('research') / (name + '.py') for name in
               ('reference_fit', 'train', 'runtime', 'execution', 'fast_runtime', 'token_features', 'copy_curriculum')]
    command = ['--direction', args.direction, '--run', args.run, '--steps', str(args.steps),
               '--calibration', '128', '--rank', '16', '--accumulate', '8',
               '--support', '3', '--learning-rate', '0.00001', '--normalization', 'pre_norm']
    record = dict(arguments=vars(args), train_arguments=command,
                  source='https://onetriangle.ai/blog/cache-transfer',
                  code_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in tracked},
                  initialization='Uncentered (X^T X + 0.01 I) W = X^T Y; separate K/V; zero bias; FP64 statistics and solve, exported FP32.',
                  objective='Teacher continuation KL on natural document continuations; no reference answer or synthetic copy curriculum.',
                  disclosed_choices='Pair-specific shared-boundary alignment; pre-key-normalization capture; three depth-nearest source layers; 128 calibration documents; 32 warmup steps; learning rate 1e-5.',
                  limitation='Independent adaptation of the public description, not OneTriangle weights or serving implementation. Source-layer exceptions, data and other unpublished details are unavailable. Native sink/tail repair is evaluated separately.')
    spec = root / 'reference-spec.json'
    if spec.exists():
        if json.loads(spec.read_text()) != record:
            raise ValueError('Reference specification changed')
    elif any(root.iterdir()):
        raise ValueError('Reference fit requires a new run directory')
    write_json(spec, record)
    original_ridge, original_example, original_argv = train.Ridge, train.example, sys.argv

    def continuation(runner, rows, index):
        return original_example(runner, rows, 2 * index + 1)

    # Keep the common optimizer and checkpoint code identical to the main study.
    # The outer specification records both substitutions and its own code hash.
    try:
        train.Ridge = UncenteredRidge
        train.example = continuation
        sys.argv = [str(Path(train.__file__)), *command]
        train.main()
    finally:
        train.Ridge, train.example, sys.argv = original_ridge, original_example, original_argv
    write_json(root / 'reference-complete.json', dict(
        specification_sha256=sha256(spec.read_bytes()).hexdigest(),
        adapter_sha256=sha256((root / 'best.safetensors').read_bytes()).hexdigest()))


if __name__ == '__main__':
    main()
