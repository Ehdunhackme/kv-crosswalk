"""Small, fixed paired generation test. Uses no development outputs for scoring."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time
import torch

from common import gpu_idle_for_us,write_json
from research.anchor_repair import refresh
from research.segment_runtime import SegmentTransfer
from research.inference import decode, native_protocol
from research.metrics import score_result
from research.needle_audit import identifier_set
from research.checkpoint_archive import digest


TASKS = {'ruler_niah_multikey_3_16384':8,'ruler_niah_multikey_3_4096':4,
         'ruler_niah_multikey_2_16384':4,'hotpot':8}
ROOT = Path('results/research-v2/quick-anchor-v1')


def samples():
    blocks = defaultdict(list)
    for name in ('ruler/manifest.jsonl','full-manifest.jsonl'):
        for line in (Path('.cache/research-v2')/name).open():
            r = json.loads(line)
            if r['task'] in TASKS:
                blocks[r['task']].append(r)
    for k,n in TASKS.items():
        ordered = sorted(blocks[k],key=lambda r:sha256(('quick-v1/'+k+'/'+r['case']).encode()).digest())
        assert len(ordered)>=n
        yield from ordered[:n]


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def run(d,rows,adapter):
    gpu_idle_for_us()
    model=SegmentTransfer(d)
    model.source_chunk=0
    model.adapter(adapter)
    for i,r in enumerate(rows):
        path=ROOT / d/f'{i:02}.json'
        if path.exists():
            continue
        gpu_idle_for_us()
        start=now()
        prefix=model.mapped(r['doc'])
        mapped=now()
        result=dict(task=r['task'],case=r['case'],docid=r['docid'],tokens=prefix.shape[2]-len(model.th),
                    mapping_ms=(mapped-start)*1000)
        for arm in ('joint','refresh'):
            if arm=='refresh':
                t=now()
                region=refresh(model,prefix,r['doc'],r['question'])
                result.update(refresh_ms=(now()-t)*1000,region=region)
            a=decode(model.dst,model.tt,model.target_name,prefix,r['question'],128)
            text=a['text']
            result[arm]=dict(text=text,finish=a['finish_reason'],score=score_result(r,text),
                             strict=identifier_set(r,text)[0] if r['task'].startswith('ruler_') else None)
        del prefix
        write_json(path,result)
        print(d,i,r['task'],result['region'],result['joint']['score'],result['refresh']['score'],flush=True)


def main():
    torch.set_float32_matmul_precision('high')
    rows=list(samples())
    adapters={d:Path('results/research-v2/joint-copy-768')/d/'portable.safetensors' for d in ('reverse','forward')}
    ROOT.mkdir(exist_ok=True,parents=True)
    spec=dict(tasks=TASKS,case_hashes=[sha256(json.dumps(r,sort_keys=True).encode()).hexdigest() for r in rows],
              adapters={k:digest(p) for k,p in adapters.items()},limit=128,budget=128,protocol=native_protocol(),
              hashes={p:digest(Path('research')/(p+'.py')) for p in ('quick','anchor_repair','segment_runtime','runtime','inference','metrics')})
    config=ROOT / 'config.json'
    if config.exists() and spec!=json.loads(config.read_text()):
        raise ValueError('Protocol changed')
    write_json(config,spec)
    for d,p in adapters.items():
        (ROOT / d).mkdir(exist_ok=True)
        run(d,rows,p)
        torch.cuda.empty_cache()
    write_json(ROOT / 'complete.json',dict(rows=len(rows),directions=2,outputs=len(rows)*4))


if __name__=='__main__':
    main()
