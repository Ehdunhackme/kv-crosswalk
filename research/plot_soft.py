"""Render the paired alignment pilot and the earlier TTFT trials from saved evidence."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from research.plot import save, setup
from research.plot_full import DIRECTIONS
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


GRAY, BLUE, ORANGE, GREEN = '#4D5863', '#006BA5', '#CE5500', '#00866B'
GRID, SHADE = '#DDE1E5', '#F3F6F8'
METHODS = [
    ('joint', 'Joint map', GRAY, 's'),
    ('fixed', 'Joint + 128 tokens', BLUE, 'o'),
    ('soft', 'Soft alignment', ORANGE, '^'),
    ('adaptive', 'Soft + adaptive repair', GREEN, 'D'),
]
TASKS = [
    ('ruler_niah_multikey_3_4096', 'UUID · 4k', 2),
    ('ruler_niah_multikey_3_16384', 'UUID · 16k', 4),
    ('ruler_niah_multikey_2_16384', 'Number · 16k', 2),
    ('hotpot', 'HotpotQA · F1', 6),
]
LENGTHS = [256, 512, 1024, 2048, 4096, 8192, 16384]


def legend(fig, styles, lines=False):
    handles = [Line2D([], [], label=name, marker=marker, color=color,
                      ls='-' if lines else 'none', ms=5)
               for _, name, color, marker in styles]
    fig.legend(handles=handles, ncol=len(styles), frameon=False, loc='upper center',
               columnspacing=1.5, handlelength=1.6 if lines else 1, handletextpad=.35)


def rows(ax, labels, ticks, limits, xlabel):
    ax.set_ylim(len(labels) - .5, -.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(ticks)
    ax.set_xlim(*limits)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis='y', length=0, pad=7)
    ax.spines['left'].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x', lw=.55, color=GRID)
    for y in range(1, len(labels), 2):
        ax.axhspan(y - .5, y + .5, color=SHADE, zorder=-1)


def point(ax, y, center, low, high, color, marker):
    ax.hlines(y, low, high, color=color, lw=1.25)
    ax.plot(center, y, marker=marker, ls='none', color=color, ms=5.4,
            mec='white', mew=.4, zorder=3)


def quality(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.9))
    labels = [f'{name}  (n={n})' for _, name, n in TASKS]
    for i, (direction, title) in enumerate(DIRECTIONS):
        cases = data[direction]['cases']
        ax = axes[i]
        ax.set_title(title, pad=8)
        rows(ax, labels if not i else [''] * 4, [0, 25, 50, 75, 100], (-4, 104), 'Score (0–100)')
        # Each question has its own document. Reuse draws across methods and directions.
        rng = np.random.default_rng(734)
        for y, (task, _, n) in enumerate(TASKS):
            group = [r for r in cases if r['task'] == task]
            if len(group) != n or len({r['docid'] for r in group}) != n:
                raise ValueError(f'Expected {n} distinct documents for {task}')
            scores = np.array([[100 * r[key]['score'] for key, *_ in METHODS] for r in group])
            draws = rng.integers(n, size=(3000, n))
            low, high = np.percentile(scores[draws].mean(axis=1), [2.5, 97.5], axis=0)
            for j, (_, _, color, marker) in enumerate(METHODS):
                point(ax, y + (j - 1.5) * .21, scores[:, j].mean(), low[j], high[j], color, marker)
    legend(fig, METHODS)
    fig.subplots_adjust(left=.23, right=.98, top=.815, bottom=.145, wspace=.14)
    save(fig, out, 'soft-quality')


def repair(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(7, 3.55))
    labels = ['ID lookups  (n=8)', 'HotpotQA  (n=6)']
    for i, (direction, title) in enumerate(DIRECTIONS):
        axes[0, i].set_title(title, pad=7)
        rows(axes[0, i], labels if not i else ['', ''], [0, 64, 128, 192],
             (-9, 203), 'Receiver tokens reread')
        rows(axes[1, i], labels if not i else ['', ''], [0, 50, 100, 150, 200],
             (-9, 211), 'Adaptive repair time (ms)')
        for y, task in enumerate(('ids', 'hotpot')):
            group = [r for r in data[direction]['cases'] if (r['task'] == 'hotpot') == bool(y)]
            fixed = [b - a for a, b in (r['fixed_span'] or (0, 0) for r in group)]
            adaptive = [r['decision']['stop'] - r['decision']['start'] for r in group]
            times = [r['added_ms'] for r in group]
            for ax, pos, values, style in [(axes[0, i], y - .16, fixed, METHODS[1]),
                                           (axes[0, i], y + .16, adaptive, METHODS[3]),
                                           (axes[1, i], y, times, METHODS[3])]:
                point(ax, pos, np.median(values), min(values), max(values), *style[2:])
            summary = data[direction]['summary'][task]
            if (np.median(adaptive) != summary['median_repaired_tokens']
                    or np.median(times) != summary['median_extra_ms']):
                raise ValueError('Repair medians differ from saved summary')
    legend(fig, [METHODS[1], METHODS[3]])
    fig.subplots_adjust(left=.20, right=.98, top=.80, bottom=.15, wspace=.14, hspace=.85)
    save(fig, out, 'soft-repair')


def training(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(7, 4), sharey='row', sharex=True)
    styles = [(0, 'Natural text', GRAY, 's'), (1, 'UUID · 4k+', BLUE, 'o'),
              (2, 'UUID · 16k+', ORANGE, '^')]
    for i, (direction, title) in enumerate(DIRECTIONS):
        updates = data[direction]['updates']
        if [r['step'] for r in updates] != list(range(1, 25)):
            raise ValueError('Expected the 24-step pilot')
        axes[0, i].set_title(title, pad=7)
        for j, (metric, label) in enumerate([('attention_kl', 'Attention KL (nats)'),
                                             ('relative_context_mse', 'Relative readout MSE')]):
            ax = axes[j, i]
            for offset, _, color, marker in styles:
                batch = updates[offset::3]
                ax.plot([r['step'] for r in batch], [r[metric] for r in batch],
                        color=color, marker=marker, ms=4.2, lw=1.1)
            ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
            ax.set_yticks([0, 1, 2, 3, 4] if j == 0 else [0, 2, 4, 6])
            ax.set_ylim(0, 5 if j == 0 else 7.4)
            ax.grid(axis='y', color=GRID, lw=.55)
            if not i:
                ax.set_ylabel(label)
        axes[1, i].set_xlabel('Optimizer update')
    legend(fig, styles, lines=True)
    fig.subplots_adjust(left=.08, right=.98, top=.82, bottom=.14, wspace=.14, hspace=.17)
    save(fig, out, 'soft-training')


def controls(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(7, 3.55))
    styles = [METHODS[0], ('soft_torch', 'Soft · PyTorch', BLUE, 'o'),
              ('soft_triton', 'Soft · Triton', ORANGE, '^')]
    for i, (direction, title) in enumerate(DIRECTIONS):
        trials = data[direction]['control']['rows']
        if len(trials) != 4 or any(t['target_tokens'] < 16384 for t in trials):
            raise ValueError('Incomplete 16k control')
        axes[0, i].set_title(title, pad=7)
        labels = [s[1] if not i else '' for s in styles]
        rows(axes[0, i], labels, [850, 875, 900, 925, 950] if not i else [1300, 1325, 1350, 1375],
             (840, 956) if not i else (1290, 1389), 'Prefix time (ms)')
        rows(axes[1, i], labels, [3.5, 3.55, 3.6, 3.65, 3.7] if not i else [1.6, 1.7, 1.8, 1.9],
             (3.49, 3.715) if not i else (1.58, 1.93), 'Attention KL (nats)')
        for j, (key, _, color, marker) in enumerate(styles):
            for ax, field, reduce in [(axes[0, i], 'prefix_ms', np.median),
                                      (axes[1, i], 'attention_kl', np.mean)]:
                vals = [r[key][field] for r in trials]
                point(ax, j, reduce(vals), min(vals), max(vals), color, marker)
    fig.subplots_adjust(left=.16, right=.98, top=.88, bottom=.15, wspace=.14, hspace=.72)
    save(fig, out, 'soft-prefix')


def kernel(records, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.85))
    styles = [(True, 'With key normalization', BLUE, 'o'),
              (False, 'Without key normalization', GRAY, 's')]
    lengths = [1, 73, 4096, 16384]
    by_shape = {(r['tokens'], r['norm']): r for r in records}
    if len(records) != 8 or len(by_shape) != 8:
        raise ValueError('Unexpected kernel shapes')
    axes[0].set_title('Projection speedup', pad=8)
    axes[1].set_title('Error against PyTorch', pad=8)
    rows(axes[0], ['1 token', '73 tokens', '4k tokens', '16k tokens'],
         [1, 1.5, 2, 2.5, 3], (.79, 3.25), 'PyTorch time / Triton time')
    axes[0].axvline(1, color=GRAY, ls='--', lw=.85)
    axes[1].set_xscale('log')
    rows(axes[1], [''] * 4, [1e-5, 1e-4, 1e-3], (3e-6, 1.3e-3), 'Relative L2 error')
    axes[1].minorticks_off()
    for y, n in enumerate(lengths):
        for (norm, _, color, marker), offset in zip(styles, [-.15, .15]):
            r = by_shape[n, norm]
            for ax, x in zip(axes, [r['torch_ms'] / r['triton_ms'], r['relative_l2']]):
                point(ax, y + offset, x, x, x, color, marker)
    legend(fig, styles)
    fig.subplots_adjust(left=.135, right=.98, top=.745, bottom=.21, wspace=.14)
    save(fig, out, 'soft-kernel')


def first_token(timings, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.05), sharey=True)
    styles = [(('target', 'total_ms'), 'Native receiver', GRAY, 's'),
              (('transfer', 'total_ms'), 'Full transfer', ORANGE, '^'),
              (('transfer', 'handoff_ms'), 'Cached sender', BLUE, 'o')]
    for ax, (direction, title) in zip(axes, DIRECTIONS):
        ax.set_title(title, pad=8)
        for (arm, metric), _, color, marker in styles:
            values = [[r['arms'][arm][metric] for r in timings[direction] if r['length'] == n]
                      for n in LENGTHS]
            if any(len(group) != 16 for group in values):
                raise ValueError('Expected 16 timing trials per length')
            lo, mid, hi = np.percentile(values, [25, 50, 75], axis=1)
            ax.fill_between(LENGTHS, lo, hi, color=color, alpha=.18, lw=0)
            ax.plot(LENGTHS, mid, color=color, marker=marker, lw=1.3, ms=4.8)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xticks(LENGTHS, ['256', '512', '1k', '2k', '4k', '8k', '16k'])
        ticks = [40, 80, 160, 320, 640, 1280]
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.set_ylim(30, 1650)
        ax.minorticks_off()
        ax.grid(axis='y', lw=.55, color=GRID)
        ax.set_xlabel('Document length (tokens)')
    axes[0].set_ylabel('Time to first token (ms)')
    legend(fig, styles, lines=True)
    fig.subplots_adjust(left=.105, right=.98, top=.755, bottom=.18, wspace=.12)
    save(fig, out, 'segmented-ttft')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('figures/research-v2'))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    inputs = {}

    def read(path):
        raw = Path(path).read_bytes()
        inputs[path] = sha256(raw).hexdigest()
        return json.loads(raw)

    pilot = read('evidence/soft-v3.json')
    data = pilot['directions']
    timings = {d: read(f'evidence/segmented-timing/{d}.json') for d, _ in DIRECTIONS}
    if data['forward']['pilot']['cases'] != data['reverse']['pilot']['cases']:
        raise ValueError('Pilot directions must use the same questions')
    setup()
    os.environ.setdefault('SOURCE_DATE_EPOCH', '0')
    plt.rcParams['svg.hashsalt'] = 'kv-crosswalk'
    quality(data, out)
    repair(data, out)
    training(data, out)
    controls(data, out)
    kernel(pilot['kernel'], out)
    first_token(timings, out)
    provenance = dict(inputs=inputs, generator='python -m research.plot_soft',
                      soft_quality='Document bootstrap, 3000 draws per task, seed 734, 95% percentile intervals.',
                      soft_repair='Median and range. Skipped windows count as zero tokens.',
                      soft_training='One observation per update, grouped by training schedule.',
                      soft_prefix='Median time, mean KL and observed ranges over four documents.',
                      soft_kernel='Ratio of median projection times and relative L2 error by shape.',
                      segmented_ttft='Separate joint adapter study. Median and interquartile range over 16 trials.')
    (out / 'soft-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n',
                                             encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
