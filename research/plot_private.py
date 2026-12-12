"""Plot complete private generation results with native controls."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from research.plot import setup, save, COLORS, MARKERS
from research.plot_full import DIRECTIONS
from research.report import audit
from research.needle_audit import analyze


TASKS = [('niah_single_3', 'Single UUID'), ('niah_multikey_3', 'Multi-key UUID'),
         ('niah_multivalue', 'Multiple values'), ('niah_multiquery', 'Multiple queries'),
         ('vt', 'Variable tracing'), ('cwe', 'Common words'), ('fwe', 'Frequent words')]
ARMS = [('source','Native sender'), ('transfer','Transferred receiver'), ('target','Native receiver')]


def draw(data, out, stem):
    fig, axes = plt.subplots(len(data), 2, squeeze=False, figsize=(7, 3.45*len(data)+.38))
    for i, (direction, report) in enumerate(data.items()):
        for ax, length in zip(axes[i], [4096,16384]):
            ax.grid(axis='x', color='#DFE3E5', lw=.55)
            ax.set_xticks([0,25,50,75,100])
            ax.set_xlim(-2,102)
            ax.set_ylim(len(TASKS)-.5,-.5)
            ax.spines['left'].set_visible(False)
            ax.tick_params(axis='y',length=0, pad=6)
            ax.set_yticks(range(len(TASKS)), [label if length == 4096 else '' for _,label in TASKS])
            ax.set_title(f'{length//1024}k context', fontsize=10)
            ax.set_xlabel('RULER score (%)')
            for y,(key,_) in enumerate(TASKS):
                if y%2:
                    ax.axhspan(y-.5,y+.5,color='#F5F7F8',zorder=-1)
                for (arm,_),offset in zip(ARMS,[-.23,0,.23]):
                    estimate = report['tasks'][f'ruler_{key}_{length}'][arm]
                    ax.hlines(y+offset,estimate['lo'],estimate['hi'],color=COLORS[arm],lw=1.1)
                    ax.plot(estimate['score'],y+offset,marker=MARKERS[arm],color=COLORS[arm],
                            ls='none',ms=4.9,mec='white',mew=.35)
        axes[i,0].annotate(dict(DIRECTIONS)[direction],xy=(0,1),xycoords='axes fraction',
                           xytext=(-81,18),textcoords='offset points',fontsize=10)
    legend = [Line2D([],[],marker=MARKERS[a],ls='none',color=COLORS[a],label=t) for a,t in ARMS]
    fig.legend(handles=legend,loc='upper center',frameon=False,ncol=3,handletextpad=.25)
    fig.subplots_adjust(left=.178,right=.977,top=1-.64/fig.get_figheight(),bottom=.42/fig.get_figheight(),
                        wspace=.14,hspace=.47)
    save(fig,out,stem)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',default='joint-copy-768')
    parser.add_argument('--directions',choices=['forward','reverse'],nargs='+',default=['forward','reverse'])
    parser.add_argument('--out',type=Path,default=Path('figures/research-v2'))
    args = parser.parse_args()
    manifest = Path('.cache/research-v2/synthetic-dev-chat512/manifest.jsonl')
    if any(json.loads(line)['max_tokens'] != 512 for line in manifest.open()):
        raise ValueError('Generation budget changed')
    data = {}
    for direction in args.directions:
        folder = Path('results/research-v2') / args.run / direction / 'copy-development'
        report = audit(folder,manifest)
        if (not report['complete'] or report['expected'] != 672 or report['config']['direction'] != direction
                or set(report['config']['arms']) != {a for a,_ in ARMS}
                or any(block['expected_questions'] != 16 for block in report['tasks'].values())):
            raise ValueError('Incomplete private comparison')
        detail = analyze(manifest,folder)
        report['retrieval'] = detail
        data[direction] = report
        print(direction, {arm:sum(v['length_terminated'][arm] for v in report['tasks'].values())
                          for arm,_ in ARMS})
    setup()
    stem = args.run+'-private-'+'-'.join(data)
    args.out.mkdir(exist_ok=True,parents=True)
    draw(data,args.out,stem)
    (args.out / (stem+'.json')).write_text(json.dumps(data,indent=2)+'\n')


if __name__ == '__main__':
    main()
