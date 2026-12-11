"""Mechanism diagnostics from completed native-key/native-value swap experiments."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from research.plot import save, setup


def wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0., center - radius), min(1., center + radius)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--directions', nargs='+', choices=('forward', 'reverse'), default=['forward', 'reverse'])
    parser.add_argument('--out', type=Path, default=Path('figures/research-v2'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setup()
    figure, axes = plt.subplots(len(args.directions), 2, figsize=(7, 2.65 * len(args.directions)), squeeze=False)
    hashes = {}
    for row_axes, direction in zip(axes, args.directions):
        folder = args.run / direction / 'oracle-copy'
        config = json.loads((folder / 'config.json').read_text())
        paths = sorted(folder.glob('[0-9][0-9][0-9].json'))
        records = [json.loads(p.read_text()) for p in paths]
        if {r['case'] for r in records} != set(config['cases']) or len(records) != len(config['cases']):
            raise ValueError('Complete every oracle case before plotting')
        hashes.update({str(p): sha256(p.read_bytes()).hexdigest() for p in [folder / 'config.json', *paths]})
        names = ('mapped', 'native-keys', 'native-values', 'native')
        if any(set(r['arms']) != set(names) for r in records):
            raise ValueError('Incomplete oracle substitutions')
        left, right = row_axes
        errors = np.array([record['per_layer_relative_kv_error'] for record in records])
        rng = np.random.default_rng(20261212)
        samples = rng.integers(0, len(records), (3000, len(records)))
        uncertainty = np.percentile(errors[samples].mean(1), [2.5, 97.5], axis=0)
        for stream, name, color, style in [(0, 'Keys', '#0072B2', '-'), (1, 'Values', '#D55E00', '--')]:
            layers = np.arange(errors.shape[1]) + 1
            left.plot(layers, errors[:, :, stream].mean(0), color=color, ls=style, label=name)
            left.fill_between(layers, uncertainty[0, :, stream], uncertainty[1, :, stream],
                              color=color, alpha=.13, linewidth=0)
        left.set_xlabel('Receiver layer')
        left.set_ylabel('Relative cache error')
        left.set_ylim(bottom=0)
        left.set_xlim(1, errors.shape[1])
        left.grid(axis='y', color='#dddddd', linewidth=.5)
        left.legend(frameon=False, fontsize=8, loc='lower left', ncol=2)
        for index, (name, color) in enumerate(zip(names, ['#777777', '#0072B2', '#D55E00', '#222222'])):
            values = [record['arms'][name]['score'] for record in records]
            if any(value not in (0., 1.) for value in values):
                raise ValueError('Wilson intervals require binary single-needle outcomes')
            successes, n = int(sum(values)), len(values)
            lower, upper = wilson(successes, n)
            point = successes / n
            right.errorbar(100 * point, index, xerr=[[100 * (point - lower)], [100 * (upper - point)]],
                           color=color, marker='o', capsize=2.5, ls='none')
            right.annotate(f'{successes}/{n}', (100 * point, index), xytext=(4 if point < .9 else -4, 8),
                           textcoords='offset points', ha='left' if point < .9 else 'right', fontsize=8)
        right.set_yticks(range(4), ['Mapped K + V', 'Native K only', 'Native V only', 'Native K + V'])
        right.set_xlim(-3, 103)
        right.set_ylim(3.45, -.5)
        right.set_xticks([0, 25, 50, 75, 100])
        right.set_xlabel('Exact UUID retrieval (%)')
        right.grid(axis='x', color='#dddddd', linewidth=.5)
        label = 'Ministral 8B → Qwen 14B' if direction == 'forward' else 'Qwen 14B → Ministral 8B'
        left.set_title(label, fontsize=10, loc='left')
        right.set_title('Native-cache substitutions', fontsize=10)
    figure.subplots_adjust(left=.08, right=.985, top=.86 if len(args.directions) == 1 else .93,
                           bottom=.21 if len(args.directions) == 1 else .11, wspace=.70, hspace=.60)
    name = 'copy-diagnostic-' + '-'.join(args.directions)
    save(figure, args.out, name)
    (args.out / (name + '-provenance.json')).write_text(json.dumps(dict(inputs=hashes,
        generator='python -m research.plot_copy_diagnostic',
        uncertainty='Cache curves: mean and 95% case-bootstrap intervals, 3000 draws. Binary retrieval: 95% Wilson intervals.',
        boundary='16 private-development UUID cases per direction, 4k Qwen-sized documents, 128 generated tokens. Oracle native substitutions require full receiver prefill; not deployable latency results.'), indent=2))


if __name__ == '__main__':
    main()
