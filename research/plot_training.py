import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from research.plot import COLORS, save, setup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('figures/research-v2'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.65), sharey=True)
    inputs = {}
    for ax, direction, label in zip(axes, ('forward', 'reverse'),
                                    ('Ministral 8B → Qwen 14B', 'Qwen 14B → Ministral 8B')):
        folder = args.run / direction
        completed = json.loads((folder / 'complete.json').read_text())
        paths = sorted(folder.glob('dev-*.json'))
        steps = [int(path.stem[4:]) for path in paths]
        values = [json.loads(path.read_text())['kl'] for path in paths]
        if not steps or steps[-1] != completed['steps']:
            raise ValueError('Training development curve is incomplete')
        for path in paths + [folder / 'config.json', folder / 'complete.json']:
            inputs[str(path)] = sha256(path.read_bytes()).hexdigest()
        ax.axhline(values[0], color='#777777', ls='--', linewidth=.85, label='Initial ridge map')
        ax.plot(steps, values, color=COLORS['transfer'], marker='o', markersize=3.5,
                linewidth=1.2, label='Continuation distillation')
        best = min(range(len(values)), key=values.__getitem__)
        ax.annotate(f'{values[best]:.3f}', (steps[best], values[best]), xytext=(-2, -15),
                    textcoords='offset points', ha='right', fontsize=9)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('Optimizer updates')
        ax.set_xticks([0, 128, 256, 384])
        ax.set_xlim(-10, 400)
        ax.set_ylim(0, .40)
        ax.set_yticks([0, .1, .2, .3, .4])
        ax.grid(axis='y', color='#dddddd', linewidth=.5)
    axes[0].set_ylabel('Development KL (nats/token)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.085, right=.985, top=.86, bottom=.30, wspace=.16)
    save(fig, args.out, 'development-kl')
    (args.out / 'training-provenance.json').write_text(json.dumps(dict(inputs=inputs,
        generator='python -m research.plot_training',
        note='One training seed. Means over 32 fixed development loss cases; no retraining uncertainty is estimated.'), indent=2))


if __name__ == '__main__':
    main()
