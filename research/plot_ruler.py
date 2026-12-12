import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from research.plot import save, setup


TASKS = ['niah_single_1', 'niah_single_2', 'niah_single_3', 'niah_multikey_1',
         'niah_multikey_2', 'niah_multikey_3', 'niah_multivalue', 'niah_multiquery',
         'vt', 'cwe', 'fwe', 'qa_1', 'qa_2']
NAMES = ['Single: noise', 'Single: essay', 'Single: UUID', 'Multi-key: words',
         'Multi-key: numbers', 'Multi-key: UUID', 'Multiple values', 'Multiple queries',
         'Variable tracing', 'Common words', 'Frequent words', 'QA: SQuAD', 'QA: Hotpot']
LENGTHS = [4096, 8192, 16384]


def text_color(rgb):
    channels = np.array(rgb[:3])
    linear = np.where(channels <= .04045, channels / 12.92, ((channels + .055) / 1.055) ** 2.4)
    luminance = linear @ np.array([.2126, .7152, .0722])
    return 'white' if luminance < .179 else '#000000'


def draw(data, root, differences=False):
    fig, axes = plt.subplots(1, 2, figsize=(7, 5.2), sharey=True)
    arms = ['paired_gap'] if differences else ['transfer', 'target']
    for ax, (direction, label) in zip(axes, [('forward', 'Ministral 8B → Qwen 14B'), ('reverse', 'Qwen 14B → Ministral 8B')]):
        matrix = np.array([[data[direction]['tasks'][f'ruler_{task}_{length}'][arm]['score']
                            for length in LENGTHS for arm in arms] for task in TASKS])
        image = ax.imshow(matrix, vmin=-100 if differences else 0, vmax=100,
                          cmap='RdBu' if differences else 'viridis', aspect='auto')
        for (y, x), value in np.ndenumerate(matrix):
            ax.text(x, y, f'{value:+.1f}' if differences else f'{value:.1f}', ha='center', va='center',
                    fontsize=9, color=text_color(image.cmap(image.norm(value))))
        labels = [f'{length//1024}k' + ('' if differences else (' T' if arm == 'transfer' else ' N'))
                  for length in LENGTHS for arm in arms]
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(NAMES)), NAMES, fontsize=9)
        ax.tick_params(length=0, pad=4)
        ax.set_title(label, fontsize=10, pad=28)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=.20, right=.99, top=.85, bottom=.17, wspace=.07)
    bar = fig.colorbar(image, ax=axes, location='bottom', fraction=.055, pad=.045, shrink=.8)
    bar.set_label('Transferred − native receiver (points)' if differences else 'RULER score (%)', fontsize=9)
    if not differences:
        fig.text(.60, .025, 'T: translated cache     N: native receiver', ha='center', fontsize=9)
    save(fig, root, 'ruler-gap' if differences else 'ruler-quality')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('figures/research-v2'))
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    if not all(row['complete'] for row in data.values()):
        raise ValueError('RULER evaluation is incomplete')
    setup()
    args.out.mkdir(parents=True, exist_ok=True)
    draw(data, args.out)
    draw(data, args.out, differences=True)
    (args.out / 'ruler-provenance.json').write_text(json.dumps(dict(summary=str(args.summary),
        sha256=sha256(args.summary.read_bytes()).hexdigest(), generator='python -m research.plot_ruler',
        note='128 questions per task/length; 512-token chat generation budget; confidence intervals in the source summary; independently generated lengths.'), indent=2))


if __name__ == '__main__':
    main()
