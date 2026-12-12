"""Audit the small v3 pilot and export scores without copying any source passages."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from common import write_json
from research.checkpoint_archive import digest
from research.soft_pilot import fresh, ROOT, SIZES
from research.metrics import score_result
from research.needle_audit import identifier_set

ARMS = ('joint', 'fixed', 'soft', 'adaptive')


def load(path):
    return json.loads(path.read_text())


def audit(base, direction, rows):
    folder = base / direction
    pilot = folder / 'pilot-triton'
    done, cfg = load(pilot / 'complete.json'), load(pilot / 'config.json')
    if (not done['complete'] or done['count'] != len(rows) or cfg['args']['direction'] != direction
            or done['spec'] != digest(pilot / 'config.json')
            or cfg['weights'] != digest(folder / 'alignment.safetensors')):
        raise ValueError('Incomplete pilot or mismatched checkpoint')
    for name, expected in cfg['code'].items():
        if digest(Path('research') / (name+'.py')) != expected:
            raise ValueError(f'Code changed for {name}')
    cases = []
    for i,row in enumerate(rows):
        if sha256(json.dumps(row,sort_keys=True).encode()).hexdigest() != cfg['cases'][i]:
            raise ValueError('Manifest changed')
        path = pilot / f'{i:02}.json'
        raw = load(path)
        if any(raw[k] != row[k] for k in ('case','task','docid')):
            raise ValueError('Case mismatch')
        record = {k: raw[k] for k in ('case','task','docid','tokens','fixed_span',
                                       'decision','added_ms','max_layer_relative_l2')}
        record['output_sha256'] = digest(path)
        for arm in ARMS:
            text = raw[arm]['text']
            score = (score_result(row,text) if row['task']=='hotpot'
                     else identifier_set(row,text)[0])
            if score != raw[arm]['score']:
                raise ValueError('Score mismatch')
            record[arm] = dict(score=score, finish=raw[arm]['finish'])
        plan = record['decision']
        length = plan['stop'] - plan['start']
        if (not 0 <= plan['start'] <= plan['stop'] <= raw['tokens']
                or length > min(192, raw['tokens'] // 4)
                or (plan['stop'] and length < 32)):
            raise ValueError('Invalid repair region')
        if raw['fixed_span']:
            start, stop = raw['fixed_span']
            if not 0 <= start < stop <= raw['tokens'] or stop - start != 128:
                raise ValueError('Invalid fixed window')
        if not plan['stop'] and raw['soft'] != raw['adaptive']:
            raise ValueError('Skipped repair changed prediction')
        if not raw['fixed_span'] and raw['joint'] != raw['fixed']:
            raise ValueError('Skipped fixed repair changed prediction')
        cases.append(record)
    if Counter(r['task'] for r in cases) != Counter(SIZES):
        raise ValueError('Incomplete evidence')
    summary = {}
    for name in ('ids', 'hotpot'):
        group = [r for r in cases if (r['task']=='hotpot') == (name=='hotpot')]
        summary[name] = dict(n=len(group), scores={arm:mean(r[arm]['score'] for r in group) for arm in ARMS},
                             limited={arm:sum(r[arm]['finish']=='length' for r in group) for arm in ARMS},
                             reasons=dict(Counter(r['decision']['reason'] for r in group)),
                             median_extra_ms=median(r['added_ms'] for r in group),
                             median_repaired_tokens=median(r['decision']['stop']-r['decision']['start'] for r in group))
    fit = load(folder / 'fit.json')
    updates = load(folder / 'updates.json')
    control = load(folder / 'control.json')
    training = load(folder / 'config.json')
    if (training['arguments']['direction'] != direction
            or training['parent'] != digest(ROOT / 'joint-copy-768' / direction / 'portable.safetensors')
            or training['training_data'] != digest(Path('.cache/research-v2/train.jsonl'))
            or fit['long_updates'] != sum(u['target_tokens'] >= 16384 for u in updates)
            or fit['max_tokens'] != max(u['target_tokens'] for u in updates)):
        raise ValueError('Wrong fit or training inputs')
    sources = {**training['hashes'], 'soft_control.py': control['code']}
    for name, expected in sources.items():
        if digest(Path('research') / name) != expected:
            raise ValueError(f'Code changed for {name}')
    if (fit['sha256']!=cfg['weights'] or fit['steps']!=len(updates) or
            control['adapter']!=cfg['weights'] or len(control['rows'])!=4):
        raise ValueError('Wrong control run')
    return dict(summary=summary, cases=cases, training=training, updates=updates,
                fit=fit, control=control, pilot=cfg)


def main():
    base = ROOT / 'soft-v3'
    rows = list(fresh())
    data = {d:audit(base,d,rows) for d in ('forward','reverse')}
    for direction, record in data.items():
        print(direction, record['summary'])
        for key in ('joint','soft_torch','soft_triton'):
            vals = [r[key] for r in record['control']['rows']]
            print(key,'prefix ms',median(r['prefix_ms'] for r in vals),
                  'mean attention KL',mean(r['attention_kl'] for r in vals))
    kernel = load(base/'kernel.json')
    shapes = {(n, norm) for n in (1, 73, 4096, 16384) for norm in (False, True)}
    if (len(kernel) != len(shapes) or {(r['tokens'], r['norm']) for r in kernel} != shapes
            or any(not 0 <= r['relative_l2'] < .001 for r in kernel)):
        raise ValueError('Kernel check failed')
    write_json(Path('evidence/soft-v3.json'),dict(kernel=kernel,directions=data))


if __name__=='__main__':
    main()
