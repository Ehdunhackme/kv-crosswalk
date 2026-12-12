"""Paired private comparison with both recipes paying the same boundary repair."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from research.metrics import score_result
from research.needle_audit import identifier_set
from research.plot import save, setup
from research.plot_full import DIRECTIONS
from research.plot_private import TASKS
from research.report import interval


RUNS = {'joint': 'joint-copy-768', 'separate': 'described-reference-01'}
LABELS = [('squad-development','SQuAD · F1'), ('quality','QuALITY · acc.')] + [
    (f'ruler_{task}_{length}', f'{name} · {length//1024}k')
    for task,name in TASKS for length in (4096,16384)]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def evaluate(direction):
    root = Path('results/research-v2')
    results, timing, configs = {}, {}, {}
    for method, run in RUNS.items():
        folder = root / run / direction / 'sink1-tail128-segments'
        end = json.loads((folder / 'complete.json').read_text())
        if not end['complete'] or end['quality_cases'] != 536 or end['paired_trials'] != 32:
            raise ValueError('Incomplete repair control')
        for stem in ('quality','config','trials'):
            if digest(folder / (stem+'.json')) != end[stem+'_sha256']:
                raise ValueError(f'Changed input {stem}')
        spec = json.loads((folder / 'config.json').read_text())
        if spec['arguments'] != dict(direction=direction, run=run, backend='segments'):
            raise ValueError('Unexpected repair settings')
        if digest(folder.parent/'portable.safetensors') != spec['adapter_sha256']:
            raise ValueError('Unexpected adapter')
        configs[method] = spec
        raw = defaultdict(list)
        receiver = 'qwen3-14b' if direction == 'forward' else 'ministral3-8b'
        for name, expected in spec['inputs'].items():
            if digest(Path(name)) != expected:
                raise ValueError('Manifest mismatch')
            for line in Path(name).open():
                row = json.loads(line)
                task = row['task']
                path = folder/task/(sha256(row['case'].encode()).hexdigest()+'.json')
                item = json.loads(path.read_text())
                length = row['lengths'][receiver]
                if (any(row[k] != item[k] for k in ('task','case','docid'))
                        or item['score'] != score_result(row,item['text'])
                        or length != item['document_tokens'] or item['native_tokens'] != min(length,129)):
                    raise ValueError(f'Invalid repair result {path}')
                raw[task].append(dict(docid=row.get('article',row['docid']), case=row['case'],
                    fully_native=length<=129, score=item['score'], length=int(item['finish_reason']=='length'),
                    exact=identifier_set(row,item['text'])[0] if task.startswith('ruler_niah') else None))
        saved = json.loads((folder/'quality.json').read_text())
        for task, rows in raw.items():
            if saved[task]['score'] != interval(rows):
                raise ValueError('Recomputed estimate differs')
        if set(raw) != set(dict(LABELS)) or sum(map(len,raw.values())) != 536:
            raise ValueError('Unexpected task coverage')
        results[method] = raw
        trial_rows = json.loads((folder/'trials.json').read_text())
        timing[method] = {}
        for task in sorted({r['task'] for r in trial_rows}):
            trials = [r for r in trial_rows if r['task']==task]
            if len(trials)!=8 or [r['case'] for r in trials] != [r['case'] for r in raw[task][2:10]]:
                raise ValueError('Timing sample mismatch')
            timing[method][task] = dict(n=len(trials),
                median_plain_ms=median(r['plain']['total_ms'] for r in trials),
                median_repaired_ms=median(r['repair']['total_ms'] for r in trials),
                median_added_ms=median(r['repair']['total_ms']-r['plain']['total_ms'] for r in trials),
                median_repaired_handoff_ms=median(r['repair']['handoff_ms'] for r in trials))
    a,b = configs.values()
    for k in ('native_protocol','source_chunk','sink','tail','inputs','code_sha256'):
        if a[k] != b[k]:
            raise ValueError(f'Repair protocols differ at {k}')
    comparison = {}
    for task,_ in LABELS:
        joint, separate = (results[key][task] for key in RUNS)
        diff = []
        for u,v in zip(joint, separate, strict=True):
            if any(u[k] != v[k] for k in ('case','docid','fully_native')):
                raise ValueError('Question pairing differs')
            diff.append(dict(docid=u['docid'],score=u['score']-v['score'],fully_native=u['fully_native']))
        entry = dict(gap=interval(diff), partial_gap=interval([r for r in diff if not r['fully_native']]),
                     fully_native=sum(r['fully_native'] for r in diff))
        for name, rows in zip(RUNS,[joint,separate]):
            entry[name] = dict(overall=interval(rows),partial=interval([r for r in rows if not r['fully_native']]),
                               exact=interval(rows,'exact') if task.startswith('ruler_niah') else None,
                               limited=sum(r['length'] for r in rows))
        comparison[task] = entry
    return dict(tasks=comparison,timing=timing,configs=configs)


def plot(data, out):
    fig, axes = plt.subplots(1,2,figsize=(7,5.35),sharex=True)
    styles = [('separate','Separate K/V','#006CA8','s'),('joint','Joint K/V','#C25300','o')]
    for col,(direction,name) in enumerate(DIRECTIONS):
        ax = axes[col]
        ax.set_title(name, pad=8)
        ax.spines['left'].set_visible(False)
        ax.set_ylim(len(LABELS)-.55,-.45)
        ax.set_yticks(range(len(LABELS)), [label if not col else '' for _,label in LABELS])
        ax.tick_params(axis='y',length=0,pad=6)
        ax.set_xlim(-2,102)
        ax.set_xticks([0,25,50,75,100])
        ax.grid(axis='x',lw=.55,color='#DFE3E5')
        ax.set_xlabel('Task score (0–100)')
        for y,(task,_) in enumerate(LABELS):
            if (y//2)%2:
                ax.axhspan(y-.5,y+.5,color='#F3F6F8',zorder=-1)
            for (key,_,color,marker),offset in zip(styles,[-.14,.14]):
                r=data[direction]['tasks'][task][key]['overall']
                ax.hlines(y+offset,r['lo'],r['hi'],color=color,lw=1)
                ax.plot(r['score'],y+offset,marker=marker,ls='none',color=color,ms=4.6,mec='white',mew=.35)
    legend=[Line2D([],[],label=n,color=c,marker=m,ls='none') for _,n,c,m in styles]
    fig.legend(handles=legend,ncol=2,loc='upper center',frameon=False,handletextpad=.25)
    fig.subplots_adjust(left=.218,right=.979,bottom=.094,top=.883,wspace=.13)
    save(fig,out,'paired-repair')


def main():
    report = {d:evaluate(d) for d,_ in DIRECTIONS}
    out=Path('figures/research-v2')
    out.mkdir(parents=True,exist_ok=True)
    setup()
    plot(report,out)
    (out/'paired-repair.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
