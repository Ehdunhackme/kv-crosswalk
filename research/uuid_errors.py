"""Characterize UUID answers without penalizing a repeated question key."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from research.needle_audit import UUID, identifier_set
from research.metrics import score_result
from research.plot import save, setup
from research.report import interval

CONDITIONS = [('single_3', 'One ID'), ('multikey_3', 'Multiple keys')]
STYLES = {
    'exact': ('#006CA8', 'o', 'Correct ID only'),
    'distractor': ('#D55E00', 's', 'Other ID in text'),
    'novel': ('#833B81', '^', 'ID absent from text'),
    'missing': ('#4C5862', 'x', 'No complete ID'),
    'several': ('#977000', 'D', 'Several IDs'),
}


def category(row, answer):
    if identifier_set(row, answer)[0]:
        return 'exact'
    ids = set(UUID.findall(answer.lower())) - set(UUID.findall(row['question'].lower()))
    if not ids:
        return 'missing'
    if len(ids) > 1:
        return 'several'
    return 'distractor' if ids.issubset(set(UUID.findall(row['doc'].lower()))) else 'novel'


def audit(folder, arm):
    manifest = Path('.cache/research-v2/synthetic-dev-chat512/manifest.jsonl')
    config = json.loads((folder / 'config.json').read_text())
    if (config['manifest_sha256'] != sha256(manifest.read_bytes()).hexdigest()
            or config['limit'] or arm not in config['arms']):
        raise ValueError('Unmatched evaluation or partial run')
    tasks = [f'ruler_niah_{key}_{length}' for key, _ in CONDITIONS for length in [4096, 16384]]
    blocks = {key: [] for key in tasks}
    for line in manifest.open():
        row = json.loads(line)
        task, case = row['task'], row['case']
        if task not in blocks:
            continue
        path = folder / task / arm / (sha256(case.encode()).hexdigest()+'.json')
        result = json.loads(path.read_text())
        if (row['max_tokens'] != 512 or result['status'] != 'ok' or result['arm'] != arm
                or any(row[k] != result[k] for k in ('case','docid','task'))
                or score_result(row, result['text']) != result['score']):
            raise ValueError(f'Invalid record {path}')
        cat = category(row, result['text'])
        blocks[task].append(dict(case=case, docid=row['docid'], category=cat,
                                 score=float(cat == 'exact'), standard=result['score'],
                                 source_sha256=sha256(path.read_bytes()).hexdigest()))
    report = {}
    for task, rows in blocks.items():
        if len(rows) != 16 or {int(r['case']) for r in rows} != set(range(16)):
            raise ValueError(f'Expected 16 unique cases per task for {task}')
        rows.sort(key=lambda r:int(r['case']))
        report[task] = dict(counts=dict(Counter(r['category'] for r in rows)), cases=rows,
                            exact=interval(rows), standard=interval(rows,'standard'))
    return dict(direction=config['direction'], arm=arm, config=config, tasks=report)


def draw(report, out, stem):
    fig, ax = plt.subplots(figsize=(7,2.25))
    used = set()
    for y, block in enumerate(report['tasks'].values()):
        for i, item in enumerate(block['cases']):
            group = item['category']
            used.add(group)
            color, marker, _ = STYLES[group]
            ax.plot(i, y, marker=marker, ms=6.7, color=color, mew=1.35, ls='none')
        ax.text(16.86, y, f"{block['counts'].get('exact',0)}/16",
                color='#1E2932', va='center', ha='right', fontsize=10)
    for pos in [1,3]:
        ax.axhspan(pos-.5, pos+.5, color='#F1F5F7', zorder=-1)
    ax.axhline(1.5, color='#B9C1C7', lw=.65)
    ax.set_xlim(-.55,17.2)
    ax.set_ylim(3.5,-.5)
    ax.set_yticks(range(4), [f'{name}  ·  {length}k' for _,name in CONDITIONS for length in (4,16)])
    ax.set_xticks([])
    ax.tick_params(axis='y', length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend = [Line2D([],[],marker=mark,color=color,ls='none',label=label, ms=5)
              for key,(color,mark,label) in STYLES.items() if key in used]
    fig.legend(handles=legend,loc='upper center',ncol=len(legend) if len(legend)<=4 else 3,
               handletextpad=.25,columnspacing=.95,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.18, right=.99, top=.8 if len(legend)<=4 else .67, bottom=.03)
    save(fig, out, stem)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--arm', default='transfer')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stem', required=True)
    args = parser.parse_args()
    report = audit(args.folder, args.arm)
    setup()
    args.out.mkdir(exist_ok=True,parents=True)
    draw(report, args.out, args.stem)
    (args.out / (args.stem+'-provenance.json')).write_text(json.dumps(report,indent=2)+'\n')
    for key, block in report['tasks'].items():
        print(key, block['counts'], block['standard']['score'])


if __name__ == '__main__':
    main()
