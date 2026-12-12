"""Paper-sized figures from the audited, unchanged first benchmark results."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

COLORS = {'source': '#0072B2', 'target': '#222222', 'transfer': '#D55E00', 'empty': '#888888'}
MARKERS = {'source': '^', 'target': 's', 'transfer': 'o', 'empty': 'x'}
LABELS = {'source': 'Native Ministral 8B', 'target': 'Native Qwen 14B',
          'transfer': 'Transferred Qwen 14B', 'empty': 'Question only'}
LENGTHS = [256, 512, 1024, 2048, 4096]


def setup():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 10, 'axes.titlesize': 10,
        'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 9, 'axes.linewidth': 0.65, 'lines.linewidth': 1.5,
        'lines.markersize': 4.5, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'savefig.facecolor': 'white',
    })


def save(fig, root, name):
    for extension in ('pdf', 'svg', 'png'):
        path = root / f'{name}.{extension}'
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.035)
        if extension == 'svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines()) + '\n', encoding='utf-8', newline='\n')
    plt.close(fig)


def legend(fig, arms, columns=2):
    handles = [Line2D([], [], color=COLORS[a], marker=MARKERS[a],
                      ls='--' if a == 'empty' else '-', label=LABELS[a]) for a in arms]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.52, 1.02),
               ncol=columns, frameon=False, columnspacing=1.7, handlelength=1.8)


def format_length(ax):
    ax.set_xscale('log', base=2)
    ax.set_xticks(LENGTHS, ['256', '512', '1k', '2k', '4k'])
    ax.minorticks_off()
    ax.set_xlabel('Document length (Qwen tokens)')
    ax.grid(axis='y', color='#dddddd', linewidth=.5, zorder=0)


def quality(summary, root):
    fig, axes = plt.subplots(1, 4, figsize=(7, 2.55), sharey=True)
    arms = ['source', 'transfer', 'target', 'empty']
    for i, (ax, task, name) in enumerate(zip(axes, ['boolq', 'hotpot', 'quality', 'qasper'],
                                              ['BoolQ', 'HotpotQA', 'QuALITY', 'Qasper'])):
        data = summary['tasks'][task]
        for x, arm in enumerate(arms):
            value = data[arm]
            ax.errorbar(x, value['score'], yerr=[[value['score'] - value['lo']], [value['hi'] - value['score']]],
                        color=COLORS[arm], marker=MARKERS[arm], capsize=2.5, elinewidth=1, ls='none', zorder=3)
        ax.set_title(f'({chr(97+i)}) {name}\n$n={data["n"]}$', pad=6)
        ax.set_xlim(-.55, 3.55)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xticks([])
        ax.set_xlabel('Accuracy (%)' if task in ('boolq', 'quality') else 'Answer F1')
        ax.grid(axis='y', color='#dddddd', linewidth=.5)
    axes[0].set_ylabel('Score')
    legend(fig, arms)
    fig.subplots_adjust(left=.07, right=.995, top=.66, bottom=.19, wspace=.15)
    save(fig, root, 'public-quality')


def context(summary, root):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for arm in ['source', 'target', 'empty', 'transfer']:
        values = [summary['sweep'][str(length)][arm] for length in LENGTHS]
        ax.plot(LENGTHS, [v['score'] for v in values], marker=MARKERS[arm], color=COLORS[arm],
                ls='--' if arm == 'empty' else '-', label=LABELS[arm])
        if arm == 'transfer':
            ax.fill_between(LENGTHS, [v['lo'] for v in values], [v['hi'] for v in values],
                            color=COLORS[arm], alpha=.13, linewidth=0)
    format_length(ax)
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('BoolQ accuracy (%)')
    ax.legend(loc='lower left', frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=.18, right=.98, bottom=.19, top=.97)
    save(fig, root, 'context-quality')


def latency(summary, root):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for arm, offset in [('source', -.025), ('target', 0), ('transfer', .025)]:
        values = [summary['timing'][str(length)][arm] for length in LENGTHS]
        ys = np.array([v['p50'] for v in values])
        errors = np.array([[v['p50']-v['q1'] for v in values], [v['q3']-v['p50'] for v in values]])
        ax.errorbar(np.array(LENGTHS) * 2**offset, ys, yerr=errors, marker=MARKERS[arm],
                    color=COLORS[arm], label=LABELS[arm], capsize=2, elinewidth=.8)
    format_length(ax)
    ax.set_ylim(bottom=0)
    ax.set_ylabel('Time to first token (ms)')
    ax.legend(loc='upper left', frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=.18, right=.98, bottom=.19, top=.97)
    save(fig, root, 'first-token-latency')


def labels(summary, root):
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    variants = [('Free generation', '#D55E00', 'o', '-', [summary['sweep'][str(n)]['transfer']['score'] for n in LENGTHS]),
                ('Restricted yes/no', '#0072B2', 's', '-', [summary['diagnostic'][str(n)]['transfer']['score'] for n in LENGTHS]),
                ('Valid answer format', '#009E73', '^', '--', [100 * summary['diagnostic'][str(n)]['transfer']['valid_greedy_labels'] / 48 for n in LENGTHS])]
    for name, color, marker, linestyle, values in variants:
        ax.plot(LENGTHS, values, color=color, marker=marker, ls=linestyle, label=name)
    ax.axhline(50, color='#777777', linewidth=.7, ls=':', zorder=0)
    format_length(ax)
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Questions (%)')
    ax.legend(loc='lower left', frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=.18, right=.98, bottom=.19, top=.97)
    save(fig, root, 'label-ranking')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', type=Path, default=Path('evidence/public-bench/summary.json'))
    parser.add_argument('--out', type=Path, default=Path('figures'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    setup()
    summary = json.loads(args.summary.read_text())
    for draw in (quality, context, latency, labels):
        draw(summary, args.out)
    provenance = dict(source=str(args.summary), sha256=sha256(args.summary.read_bytes()).hexdigest(),
                      kind='redesign of the original frozen-adapter results', generator='python -m research.plot',
                      uncertainty='Quality 95% document-cluster bootstrap; timing median and IQR')
    (args.out / 'provenance.json').write_text(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
