"""Matched-budget development outcomes; final benchmark scores live elsewhere."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from research.plot import save, setup
from research.plot_copy_diagnostic import wilson
from research.report import interval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('results/research-v2'))
    parser.add_argument('--out', type=Path, default=Path('figures/research-v2'))
    parser.add_argument('--capacity-control', action='store_true')
    args = parser.parse_args()
    setup()
    args.out.mkdir(parents=True, exist_ok=True)
    experiments = [('group-copy-pilot', 'Separate K/V', '#777777', 'o'),
                   ('joint-copy-pilot', 'Joint K/V', '#0072B2', 'D'),
                   ('identity-copy-pilot', 'Token identity', '#D55E00', '^')]
    if args.capacity_control:
        experiments[0] = ('group-copy-pilot', 'Separate, 3 layers', '#777777', 'o')
        experiments.insert(1, ('group6-copy-pilot', 'Separate, 6 layers', '#777777', 'P'))
    native_position = len(experiments)
    figure, axes = plt.subplots(1, 4, figsize=(7, 2.75), sharey=True)
    hashes = {}
    evaluation_protocol = None
    cohorts = {}

    def read(path):
        hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())

    for x, (run, name, color, marker) in enumerate(experiments):
        folder = args.root / run / 'forward'
        config = read(folder / 'config.json')
        if any(config[key] != value for key, value in dict(steps=128, calibration=128, accumulate=4,
                learning_rate=.00001, copy_every=4, dev_copy_every=4, calibration_copy_every=4).items()):
            raise ValueError('Pilot budgets differ')
        complete = read(folder / 'copy-development/completion.json')
        evaluated = read(folder / 'copy-development/config.json')
        protocol = {key: evaluated[key] for key in ('manifest_sha256', 'max_tokens', 'native_protocol', 'tasks')}
        if evaluation_protocol is not None and evaluation_protocol != protocol:
            raise ValueError('Pilot evaluation protocols differ')
        evaluation_protocol = protocol
        if not complete['complete'] or complete['expected'] != 96:
            raise ValueError('Pilot copying check incomplete')
        for panel, task in enumerate(('ruler_niah_single_3_4096', 'ruler_niah_multikey_3_4096')):
            for arm, position in [('transfer', x), *([('target', native_position)] if x == 0 else [])]:
                rows = [read(p) for p in sorted((folder / 'copy-development' / task / arm).glob('*.json'))]
                if len(rows) != 16 or any(r['status'] != 'ok' or r['score'] not in (0., 1.) for r in rows):
                    raise ValueError('Expected 16 resolved binary retrieval cases')
                mean = sum(r['score'] for r in rows) / 16
                lower, upper = wilson(round(mean * 16), 16)
                axes[panel].errorbar(position, mean * 100, yerr=[[100*(mean-lower)], [100*(upper-mean)]],
                                    color=color if arm == 'transfer' else '#222222',
                                    marker=marker if arm == 'transfer' else 's', capsize=2, ls='none')
        for panel, origin in enumerate(('squad-train', 'quality-train'), 2):
            for stem, position in [('best-transfer', x), *([('ridge-target', native_position)] if x == 0 else [])]:
                rows = [read(p) for p in sorted((folder / 'development').glob(stem + '-*.json'))]
                rows = [r for r in rows if r['origin'] == origin]
                if len(rows) != 16:
                    raise ValueError('Natural-development check incomplete')
                cohort = sorted((r['article'], r['docid'], r['answer']) for r in rows)
                if panel in cohorts and cohort != cohorts[panel]:
                    raise ValueError('Natural-development cohorts differ')
                cohorts[panel] = cohort
                estimate = interval([dict(docid=r['article'], score=r['score']) for r in rows])
                axes[panel].errorbar(position, estimate['score'],
                    yerr=[[estimate['score']-estimate['lo']], [estimate['hi']-estimate['score']]],
                    color=color if stem == 'best-transfer' else '#222222',
                    marker=marker if stem == 'best-transfer' else 's', capsize=2, ls='none')
    for panel, (axis, title, metric) in enumerate(zip(axes,
            ('Single UUID', 'UUID-key lookup', 'Short QA', 'Long choice'),
            ('Exact retrieval (%)', 'Exact retrieval (%)', 'Answer F1', 'Accuracy (%)'))):
        axis.set_title(f'({chr(97 + panel)}) {title}\n$n=16$', fontsize=9)
        axis.set_ylim(-3, 103)
        axis.set_yticks([0, 25, 50, 75, 100])
        axis.set_xticks([])
        axis.set_xlim(-.5, native_position + .5)
        axis.set_xlabel(metric, fontsize=9)
        axis.grid(axis='y', color='#dddddd', linewidth=.5)
    axes[0].set_ylabel('Score')
    handles = [Line2D([], [], color=color, marker=marker, ls='none', label=name) for _, name, color, marker in experiments]
    handles.append(Line2D([], [], color='#222222', marker='s', ls='none', label='Native Qwen'))
    figure.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False,
                  fontsize=8 if args.capacity_control else 9,
                  columnspacing=1.1, handletextpad=.3)
    figure.subplots_adjust(left=.065, right=.99, top=.70, bottom=.19, wspace=.16)
    name = 'copy-pilot-capacity' if args.capacity_control else 'copy-pilot-comparison'
    save(figure, args.out, name)
    (args.out / (name + '-provenance.json')).write_text(json.dumps(dict(inputs=hashes,
        generator='python -m research.plot_pilots' + (' --capacity-control' if args.capacity_control else ''),
        protocol='Ministral 8B to Qwen 14B; 128 calibration documents, 128 updates, one training seed; 128-token generation allowance. Private development, not public benchmark estimates.',
        capacity='Joint K/V doubles contextual input width relative to three-layer separate K/V. Six-layer separate K/V matches its feature width and map parameter count. Token identity adds receiver-derived features and uses overlap alignment.',
        uncertainty='95% Wilson intervals for UUID retrieval. Natural tasks: 3000 whole-article bootstrap draws across 12 articles per task, with questions weighted equally.'), indent=2))


if __name__ == '__main__':
    main()
