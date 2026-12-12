"""Audit all 96 predictions, including missed anchors, before comparing scores."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from research.quick import ROOT, TASKS, samples
from research.needle_audit import identifier_set
from research.metrics import score_result
from research.report import interval
from common import write_json


def main():
    rows=list(samples())
    config=json.loads((ROOT / 'config.json').read_text())
    done=json.loads((ROOT / 'complete.json').read_text())
    if done['outputs'] != 4*len(rows) or len(rows)!=24:
        raise ValueError('Expected 96 answers')
    if config['case_hashes'] != [sha256(json.dumps(r,sort_keys=True).encode()).hexdigest() for r in rows]:
        raise ValueError('Input mismatch')
    for name, expected in config['hashes'].items():
        if sha256(Path('research',name+'.py').read_bytes()).hexdigest()!=expected:
            raise ValueError('Code changed')
    report=dict(config=config, directions={})
    for d in ('forward','reverse'):
        blocks=defaultdict(list)
        for i,r in enumerate(rows):
            path=ROOT / d / f'{i:02}.json'
            raw=path.read_bytes()
            record=json.loads(raw)
            if any(record[k]!=r[k] for k in ('case','docid','task')):
                raise ValueError('Case mismatch')
            n=r['lengths']['qwen3-14b' if d=='forward' else 'ministral3-8b']
            region=record['region']
            if record['tokens']!=n or (region and not (0<=region[0]<region[1]<=n and region[1]-region[0]==128)):
                raise ValueError('Window mismatch')
            item=dict(case=r['case'],task=r['task'],docid=r['docid'],region=region,tokens=n,
                      refresh_ms=record['refresh_ms'],sha256=sha256(raw).hexdigest())
            for arm in ('joint','refresh'):
                a=record[arm]
                if a['score']!=score_result(r,a['text']):
                    raise ValueError('Score mismatch')
                if r['task']!='hotpot' and a['strict']!=identifier_set(r,a['text'])[0]:
                    raise ValueError('Identifier mismatch')
                item[arm]=a['strict'] if r['task']!='hotpot' else a['score']
                item[arm+'_limited']=a['finish']=='length'
            if not region and record['joint']['text']!=record['refresh']['text']:
                raise ValueError('Output changed without repair')
            item['score']=item['refresh']-item['joint']
            blocks[r['task']].append(item)
        blocks['all_ids']=[r for t,group in blocks.items() if t!='hotpot' for r in group]
        results={}
        for t,items in blocks.items():
            active=[r for r in items if r['region']]
            results[t]=dict(n=len(items),active=len(active),joint=interval(items,'joint'),
                refresh=interval(items,'refresh'),paired_change=interval(items),
                wins=sum(r['score']>0 for r in items),losses=sum(r['score']<0 for r in items),
                median_extra_ms=median(r['refresh_ms'] for r in active) if active else None,
                limited={a:sum(r[a+'_limited'] for r in items) for a in ('joint','refresh')})
            print(d,t,len(items),len(active),*[round(results[t][a]['score'],2) for a in ('joint','refresh')],
                  results[t]['wins'],results[t]['losses'],round(results[t]['median_extra_ms'] or 0,1),results[t]['limited'])
        report['directions'][d]=dict(summary=results,cases=[v for k in TASKS for v in blocks[k]])
    write_json(Path('figures/research-v2/quick-anchor.json'),report)


if __name__=='__main__':
    main()
