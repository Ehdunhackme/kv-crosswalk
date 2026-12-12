"""Render the two-method figures from audited, paired outputs only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np

from research.plot import setup, save
from research.plot_full import TASKS, DIRECTIONS
from research.plot_ruler import TASKS as RULER, NAMES, LENGTHS

BLUE, RED, INK = '#006CA8', '#C25300', '#242D36'
METHODS = [('reference', 'Separate K/V', BLUE, 's'), ('candidate', 'Joint K/V', RED, 'o')]
LENGTH_STYLE = [(BLUE, 'o'), (INK, 's'), (RED, '^')]


def point(ax, y, estimate, color, marker, field='score'):
    value, lo, hi = (estimate[k] for k in (field, 'lo', 'hi'))
    if not np.isfinite([value, lo, hi]).all() or lo > hi:
        raise ValueError('Invalid interval')
    # A percentile interval need not contain its point estimate.
    ax.hlines(y, lo, hi, color=color, lw=1.1, zorder=2)
    ax.plot(value, y, marker=marker, color=color, ls='none', ms=4.7,
            markeredgewidth=.35, markeredgecolor='white', zorder=3)


def axis(ax, names, center):
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis='y', length=0, pad=6)
    ax.set_ylim(len(names) - .5, -.5)
    ax.spines['left'].set_visible(False)
    ax.axvline(center, color='#59646C', lw=.9, ls='--', zorder=1)
    ax.grid(axis='x', color='#DFE3E5', lw=.55, zorder=0)
    for y in range(1, len(names), 2):
        ax.axhspan(y-.5, y+.5, color='#F5F7F8', zorder=-1)


def handles(styles):
    return [Line2D([], [], color=color, marker=marker, ls='none', label=name)
            for name, color, marker in styles]


def public_figure(data, timings, out):
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.65), sharex='col')
    for row, (direction, name) in enumerate(DIRECTIONS):
        left, right = axes[row]
        left.set_title(name, loc='left', pad=7, color=INK)
        axis(left, ['BoolQ · acc.', 'HotpotQA · F1', 'QuALITY · acc.', 'Qasper · F1'], 0)
        axis(right, [''] * 4, 1)
        for y, (task, _) in enumerate(TASKS):
            est = data[direction][task]['paired_difference']
            point(left, y, est, INK, 'D')
            left.text(1.04, y, f"{est['score']:+.1f}".replace('-', '−'),
                      transform=left.get_yaxis_transform(), va='center', fontsize=9)
            for offset, (key, _, color, marker) in zip([-.14, .14], METHODS):
                point(right, y + offset, timings[direction][key][task]['full_speedup'],
                      color, marker, 'median')
    axes[0, 1].legend(handles=handles([v[1:] for v in METHODS]), loc='lower center',
                      ncol=2, bbox_to_anchor=(.5, 1), frameon=False, columnspacing=1,
                      handletextpad=.25, borderaxespad=0)
    axes[1, 0].set_xlabel('Joint − separate (points)')
    axes[1, 1].set_xlabel('Native / full transfer latency')
    axes[1, 1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}×'))
    for ax in axes[1]:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.margins(x=.08)
    fig.subplots_adjust(left=.154, right=.975, wspace=.28, bottom=.12, top=.92, hspace=.39)
    save(fig, out, 'matched-public')


def ruler_figure(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 5.7), sharex=True)
    for i, (direction, label) in enumerate(DIRECTIONS):
        ax = axes[i]
        axis(ax, NAMES if i == 0 else [''] * len(NAMES), 0)
        ax.set_title(label, color=INK, pad=7)
        for y, task in enumerate(RULER):
            for length, shift, (color, marker) in zip(LENGTHS, [-.24, 0, .24], LENGTH_STYLE):
                block = data[direction][f'ruler_{task}_{length}']
                point(ax, y + shift, block['paired_difference'], color, marker)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel('Joint − separate (points)')
        ax.margins(x=.07)
    styles = [(f'{n//1024}k', *style) for n, style in zip(LENGTHS, LENGTH_STYLE)]
    fig.legend(handles=handles(styles), loc='upper center', ncol=3, frameon=False, handletextpad=.2)
    fig.subplots_adjust(left=.196, right=.975, wspace=.12, bottom=.095, top=.89)
    save(fig, out, 'matched-ruler')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    args = parser.parse_args()
    root = args.study
    inputs = {}

    def read(path):
        blob = path.read_bytes()
        inputs[str(path)] = sha256(blob).hexdigest()
        return json.loads(blob)

    plan = read(root / 'study-plan.json')
    spec = plan['arguments']
    done = read(root / 'stage.json')
    if done['completed_stage'] != len(plan['commands']) or done['total'] != len(plan['commands']):
        raise ValueError('Study incomplete or plan changed')
    if (spec['candidate_run'], spec['reference_run']) != ('joint-copy-768', 'described-reference-01'):
        raise ValueError('Unexpected mapping methods')
    data = {'public': {}, 'ruler': {}}
    timings = {}
    sample = None
    for direction, _ in DIRECTIONS:
        timings[direction] = {}
        for suite in data:
            path = root / f'{suite}-{direction}-comparison.json'
            comparison = read(path)
            pairs = path.with_suffix('.pairs.jsonl')
            inputs[str(pairs)] = sha256(pairs.read_bytes()).hexdigest()
            meta = plan['data'][suite]
            if (not comparison['complete'] or comparison['direction'] != direction
                    or inputs[str(pairs)] != comparison['pairs_sha256']
                    or comparison['manifest_sha256'] != meta['manifest_sha256']
                    or {t: r['paired_difference']['n'] for t, r in comparison['tasks'].items()} != meta['tasks']):
                raise ValueError(f'Changed or incomplete comparison {path}')
            data[suite][direction] = comparison['tasks']
            for method, *_ in METHODS:
                parent = Path('results/research-v2') / spec[method+'_run'] / direction
                adapter = plan['adapter_sha256'][str(parent / 'portable.safetensors')]
                config = comparison[method+'_config']
                backend = (comparison[method+'_backend'] or {}).get('backend', 'cumsum')
                if config['adapter_sha256'] != adapter or backend != spec['backend']:
                    raise ValueError('Quality backend or checkpoint mismatch')
                if suite != 'public':
                    continue
                folder = parent / ('workload-' + backend)
                cost = read(folder / 'config.json')
                if sample is None:
                    sample = cost['sample']
                if (cost['sample'] != sample or cost['backend'] != backend or
                        any(cost[k] != config[k] for k in ('direction','native_protocol',
                            'adapter_sha256','manifest_sha256','source_chunk','matmul_precision'))):
                    raise ValueError('Timing and accuracy protocols differ')
                trials = read(folder / 'trials.json')
                if [r['case'] for r in trials] != [case for _, i, case in sample if i >= 0]:
                    raise ValueError('Wrong timing sample')
                from research.workload_timing import summarize
                timing = summarize(trials)
                if timing != read(folder / 'summary.json') or any(r['n'] != 16 for r in timing.values()):
                    raise ValueError('Timing estimates do not reproduce')
                timings[direction][method] = timing
    setup()
    out = root / 'figures'
    out.mkdir(exist_ok=True)
    public_figure(data['public'], timings, out)
    ruler_figure(data['ruler'], out)
    (out / 'matched-inputs.json').write_text(json.dumps(inputs, indent=2) + '\n')


if __name__ == '__main__':
    main()
