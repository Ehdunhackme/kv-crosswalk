"""Small paired generation study on previously unused public cases."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import torch
from common import gpu_idle_for_us, write_json
from research.adaptive_repair import apply_decision, route
from research.attention_fit import ROOT
from research.checkpoint_archive import digest
from research.identifier_repair import refresh_identifier
from research.inference import decode, native_protocol
from research.metrics import score_result
from research.needle_audit import identifier_set
from research.quick import samples, now
from research.soft_transfer import SoftTransfer

SIZES = {'ruler_niah_multikey_3_16384':4,'ruler_niah_multikey_3_4096':2,
         'ruler_niah_multikey_2_16384':2,'hotpot':6}


def fresh():
    used = {(r['task'],r['case']) for r in samples()}
    rows = {task:[] for task in SIZES}
    for name in ('ruler/manifest.jsonl','full-manifest.jsonl'):
        for line in (Path('.cache/research-v2')/name).open():
            r = json.loads(line)
            if r['task'] in rows and (r['task'],r['case']) not in used:
                rows[r['task']].append(r)
    for task,count in SIZES.items():
        cases = sorted(rows[task],key=lambda r:sha256(('soft-v3/'+task+'/'+r['case']).encode()).digest())
        if len(cases)<count:
            raise ValueError('Insufficient cases')
        yield from cases[:count]


def answer(runner,prefix,row):
    out = decode(runner.dst,runner.tt,runner.target_name,prefix,row['question'],128)
    text = out['text']
    score = (score_result(row,text) if row['task']=='hotpot' else identifier_set(row,text)[0])
    return dict(text=text,score=score,finish=out['finish_reason'])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction',choices=['forward','reverse'],required=True)
    parser.add_argument('--run',default='soft-v3')
    parser.add_argument('--backend',choices=['triton','torch'],default='triton')
    args = parser.parse_args()
    model = SoftTransfer(args.direction,args.run)
    r = model.runner
    folder = model.folder/('pilot-'+args.backend)
    folder.mkdir(exist_ok=True,parents=True)
    rows = list(fresh())
    config = dict(args=vars(args),protocol=native_protocol(),counts=SIZES,max_tokens=128,
        cases=[sha256(json.dumps(row,sort_keys=True).encode()).hexdigest() for row in rows],
        weights=digest(model.folder/'alignment.safetensors'),
        code={name:digest(Path('research')/(name+'.py')) for name in
              ('soft_pilot','soft_transfer','adaptive_repair','soft_alignment','fused_map',
               'identifier_repair','anchor_repair','inference','quick')})
    path = folder/'config.json'
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError('Use a new directory when the protocol changes')
    write_json(path,config)
    results=[]
    for i,row in enumerate(rows):
        gpu_idle_for_us()
        dest = folder/f'{i:02}.json'
        if dest.exists():
            data=json.loads(dest.read_text())
            if (data['task'],data['case'])!=(row['task'],row['case']):
                raise ValueError('Case mismatch')
            results.append(data)
            continue
        text,q = row['doc'],row['question']
        data = dict(task=row['task'],case=row['case'],docid=row['docid'])
        prefix = r.mapped(text)
        data['joint'] = answer(r,prefix,row)
        data['fixed_span'] = refresh_identifier(r,prefix,text,q)
        data['fixed'] = answer(r,prefix,row) if data['fixed_span'] else data['joint']
        del prefix
        prefix,ids,uncertainty,error = model.mapped(text,fused=args.backend=='triton',check=i==0)
        data['max_layer_relative_l2']=error
        data['tokens']=len(ids)
        data['soft']=answer(r,prefix,row)
        t=now()
        decision=route(r,prefix,text,q,uncertainty)
        apply_decision(r,prefix,ids,decision)
        data['added_ms']=(now()-t)*1000
        data['decision']=asdict(decision)
        data['adaptive']=answer(r,prefix,row) if decision.stop else data['soft']
        del prefix
        write_json(dest,data)
        results.append(data)
        print(args.direction,i,row['task'],[data[k]['score'] for k in ('joint','fixed','soft','adaptive')],
              decision.reason,decision.stop-decision.start,flush=True)
    write_json(folder/'complete.json',dict(complete=True,count=len(results),spec=digest(path)))


if __name__=='__main__':
    main()
