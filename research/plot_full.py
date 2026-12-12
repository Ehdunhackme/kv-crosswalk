import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from research.plot import COLORS, MARKERS, save, setup


TASKS = [('boolq', 'BoolQ'), ('hotpot', 'HotpotQA'), ('quality', 'QuALITY'), ('qasper', 'Qasper')]
DIRECTIONS = [('forward', 'Ministral 8B → Qwen 14B'), ('reverse', 'Qwen 14B → Ministral 8B')]
ARMS = ['source', 'transfer', 'target', 'empty']
NAMES = ['Native sender', 'Transferred receiver', 'Native receiver', 'Question only']


def quality(data, root):
    fig, axes = plt.subplots(2, 4, figsize=(7, 4.5), sharey=True)
    for i, (direction, label) in enumerate(DIRECTIONS):
        for j, (task, name) in enumerate(TASKS):
            ax = axes[i, j]
            block = data[direction]['tasks'][task]
            for x, arm in enumerate(ARMS):
                point = block[arm]
                ax.errorbar(x, point['score'], yerr=[[point['score'] - point['lo']], [point['hi'] - point['score']]],
                            color=COLORS[arm], marker=MARKERS[arm], capsize=2, ls='none', elinewidth=.8)
            ax.set_title(f'{name} · $n={block["expected_questions"]:,}$', fontsize=9)
            ax.set_xticks([])
            ax.set_xlim(-.55, 3.55)
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis='y', color='#dddddd', linewidth=.5)
            ax.set_xlabel('Accuracy (%)' if task in ('boolq', 'quality') else 'Answer F1')
        axes[i, 0].set_ylabel('Score')
        axes[i, 0].annotate(label, xy=(0, 1), xytext=(0, 31), textcoords='offset points',
                            xycoords='axes fraction', fontsize=10)
    handles = [Line2D([], [], color=COLORS[a], marker=MARKERS[a], ls='none', label=n) for a, n in zip(ARMS, NAMES)]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, fontsize=8.5,
               columnspacing=1.1, handletextpad=.4)
    fig.subplots_adjust(left=.065, right=.99, top=.81, bottom=.10, hspace=.95, wspace=.17)
    save(fig, root, 'bidirectional-quality')


def gap(data, root):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharex=True)
    for ax, (direction, label) in zip(axes, DIRECTIONS):
        for index, (task, name) in enumerate(TASKS):
            point = data[direction]['tasks'][task]['paired_gap']
            ax.errorbar(point['score'], index, xerr=[[point['score'] - point['lo']], [point['hi'] - point['score']]],
                        color=COLORS['transfer'], marker='o', capsize=2, ls='none')
        ax.axvline(0, color='#444444', linewidth=.8, ls='--')
        ax.set_yticks(range(4), [name for task, name in TASKS])
        ax.invert_yaxis()
        ax.set_ylim(3.5, -.5)
        ax.set_xlabel('Transferred − native receiver (points)')
        ax.set_title(label, fontsize=10)
        ax.grid(axis='x', color='#dddddd', linewidth=.5)
    fig.subplots_adjust(left=.10, right=.98, top=.84, bottom=.25, wspace=.42)
    save(fig, root, 'paired-quality-gap')


def timing(base, root, subdirectory='', quality_data=None):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
    hashes = {}
    for ax, (direction, label) in zip(axes, DIRECTIONS):
        folder = base / direction / subdirectory
        config = json.loads((folder / 'config.json').read_text())
        trials = json.loads((folder / 'trials.json').read_text())
        if (len(trials) != config['cases'] * len(config['lengths']) or
                any(sum(r['length'] == length for r in trials) != config['cases'] for length in config['lengths'])):
            raise ValueError('Timing coverage incomplete')
        backend_path = folder / 'backend-spec.json'
        backend = json.loads(backend_path.read_text()) if backend_path.exists() else None
        if quality_data:
            quality = quality_data[direction]
            if any(config[k] != quality['config'][k] for k in ('direction', 'adapter_sha256', 'source_chunk', 'matmul_precision', 'native_protocol')):
                raise ValueError('Quality and timing model or mapped-execution settings differ')
            measured_backend = backend['backend'] if backend else 'cumsum'
            evaluated_backend = quality.get('backend', {}).get('backend', 'cumsum') if quality.get('backend') else 'cumsum'
            if measured_backend != evaluated_backend:
                raise ValueError('Quality and timing pooling backends differ')
        for path in (folder / 'config.json', folder / 'trials.json', *([backend_path] if backend else [])):
            hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
        lengths = config['lengths']
        for arm, field, name, marker, style in [('target', 'total_ms', 'Native receiver', 's', '-'),
                                              ('transfer', 'total_ms', 'Full transfer path', 'o', '-'),
                                              ('transfer', 'handoff_ms', 'Source already cached', 'D', '--')]:
            values = [np.percentile([r['arms'][arm][field] for r in trials if r['length'] == length], [25, 50, 75]) for length in lengths]
            lower, middle, upper = np.array(values).T
            ax.errorbar(lengths, middle, yerr=[middle-lower, upper-middle], color=COLORS[arm],
                        marker=marker, ls=style, label=name, capsize=2, elinewidth=.8)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xticks(lengths, [str(n) if n < 1024 else f'{n//1024}k' for n in lengths])
        ax.minorticks_off()
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('Document length (receiver tokens)')
        ax.set_ylabel('First-token latency (ms)')
        ax.grid(axis='y', color='#dddddd', linewidth=.5)
    axes[0].legend(frameon=False, fontsize=8, loc='upper left')
    fig.subplots_adjust(left=.08, right=.99, top=.87, bottom=.20, wspace=.3)
    save(fig, root, 'bidirectional-latency')
    return hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--timing', type=Path)
    parser.add_argument('--timing-subdirectory', default='')
    parser.add_argument('--out', type=Path, default=Path('figures/research-v2'))
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    if not all(row['complete'] for row in data.values()):
        raise ValueError('Complete both evaluation directions before drawing final figures')
    args.out.mkdir(parents=True, exist_ok=True)
    setup()
    quality(data, args.out)
    gap(data, args.out)
    timing_hashes = timing(args.timing, args.out, args.timing_subdirectory, data) if args.timing else {}
    (args.out / 'provenance.json').write_text(json.dumps(dict(summary=str(args.summary),
        sha256=sha256(args.summary.read_bytes()).hexdigest(), generator='python -m research.plot_full',
        timing_input_sha256=timing_hashes,
        timing_boundary='Mapped quality and timing use the same checkpoint, pooling backend, source prefill and precision. Native quality uses chunked document prefill followed by the question; native TTFT uses one full-prompt pass, whose BF16 operation shapes can differ.',
        uncertainty='Quality: 95% document-cluster bootstrap. Timing: median and IQR.'), indent=2))


if __name__ == '__main__':
    main()
