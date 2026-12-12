"""Fit receiver-to-sender attention against native receiver attention and readouts."""
import argparse
import json
import random
from pathlib import Path
import time
from uuid import UUID

import torch
from safetensors.torch import save_file
from speculative_encoding import prompts

from common import gpu_idle_for_us, write_json
from direct.pilot import rope
from research.checkpoint_archive import digest
from research.runtime import prefill
from research.segment_runtime import SegmentTransfer
from research.soft_alignment import (CrossAlign, attention_loss, build_alignment,
                                     query_probes, source_states)

ROOT = Path('results/research-v2')
SEED = 20261216


def init_runner(direction):
    gpu_idle_for_us()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    runner = SegmentTransfer(direction)
    runner.source_chunk = 0
    adapter = ROOT / 'joint-copy-768' / direction / 'portable.safetensors'
    runner.adapter(adapter)
    if runner.meta.get('joint_kv') != 'true':
        raise ValueError('Expected joint parent')
    net = CrossAlign(runner.src.config.hidden_size,runner.dst.config.hidden_size).cuda()
    return runner, net, digest(adapter)


def registry(tok, step, goal):
    rng = random.Random(f'{SEED}/train/{step}')
    def uid():
        return str(UUID(int=rng.getrandbits(128),version=4))
    items = []
    while True:
        items.extend((uid(),uid()) for _ in range(32))
        text = '\n'.join(f'Parcel {key} has label {value}.' for key,value in items)
        if len(tok.encode(text,add_special_tokens=False)) >= goal:
            break
    third = (step//3)%3
    key,value = rng.choice(items[len(items)*third//3:len(items)*(third+1)//3])
    return text, f'What label belongs to parcel {key}? Return only the label.',value


def batches(tok, steps, long_tokens):
    rows = [json.loads(line) for line in Path('.cache/research-v2/train.jsonl').open()]
    random.Random(SEED).shuffle(rows)
    for i in range(steps):
        if i % 3 == 0:
            r = rows[i % len(rows)]
            yield r['doc'], r['question'], r['answer']
        else:
            yield registry(tok,i,4096 if i%3==1 else long_tokens)


def update(runner, net, text, question, answer, layers, optimizer, attention_weight):
    model = runner.dst
    alignment, src, dst = build_alignment(runner,text,net)
    header = len(runner.th)
    n = len(dst)
    query = prompts.render_question(runner.tt,question,model=runner.target_name,metric='free',
                                    max_tokens=128,sampling={'temperature':0.0})
    after = list(query.after_ids)
    suffix = after + runner.tt.encode(answer,add_special_tokens=False)[:32]
    # Sample question and teacher-forced answer positions. No answer is used at inference.
    select = sorted(set([max(0,len(after)-5),len(after)-1] +
                        list(range(len(after),len(suffix),max(1,(len(suffix)-len(after))//4)))))
    with torch.no_grad():
        teacher = prefill(model,runner.th+dst,chunk=2048)
        probes = query_probes(model,teacher,suffix,header+n,layers,select)
        cache = prefill(runner.src,runner.sh+src,chunk=2048,capture_pre_norm=True)
    # Propagate layer by layer to keep peak memory linear in length.
    p = alignment.weights.detach().requires_grad_()
    totals = []
    optimizer.zero_grad(set_to_none=True)
    for layer in layers:
        parts = []
        for j in runner.weights['layer_support'][layer].tolist():
            raw = source_states(runner,cache,j)
            parts.append(torch.nn.functional.embedding_bag(
                alignment.index,raw,mode='sum',per_sample_weights=p))
        stream = slice(2*layer,2*layer+2)
        y = torch.cat(parts,-1) @ runner.weights['w'][stream] + runner.weights['b'][stream]
        k,v = y.view(2,n,*runner.header.shape[-2:]).unbind(0)
        k = rope(model,runner.normalize_keys(k,layer)[None],header,False)[0]
        native = teacher.layers[layer]
        keys,values = [s[0,:,header:header+n].transpose(0,1) for s in (native.keys,native.values)]
        kl,context = attention_loss(probes[layer],keys,values,k,v)
        ((attention_weight*kl + .25*context)/len(layers)).backward()
        totals.append([kl.detach(),context.detach()])
    alignment.weights.backward(p.grad)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
    if not float(norm):
        raise ValueError('Alignment received no gradient')
    optimizer.step()
    metrics = torch.stack([torch.stack(t) for t in totals]).mean(0).tolist()
    return dict(target_tokens=n,source_tokens=len(src),layers=layers,attention_kl=metrics[0],
                relative_context_mse=metrics[1],gradient_norm=float(norm))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction',choices=('forward','reverse'),required=True)
    parser.add_argument('--run',default='soft-v3')
    parser.add_argument('--steps',type=int,default=24)
    parser.add_argument('--long-tokens',type=int,default=16384)
    parser.add_argument('--attention-weight',type=float,default=1.)
    args = parser.parse_args()
    if args.steps < 3 or args.long_tokens < 1 or args.attention_weight < 0:
        parser.error('Invalid training schedule')
    base = ROOT / args.run / args.direction
    base.mkdir(exist_ok=True,parents=True)
    if (base/'alignment.safetensors').exists():
        raise ValueError('Use a fresh run for another fit')
    runner,net,parent = init_runner(args.direction)
    config = dict(arguments=vars(args),parent=parent,seed=SEED,
                  training_data=digest(Path('.cache/research-v2/train.jsonl')),
                  hashes={p:digest(Path('research')/p) for p in ('attention_fit.py','soft_alignment.py')})
    write_json(base/'config.json',config)
    optimizer = torch.optim.AdamW(net.parameters(),lr=0.0003,weight_decay=0.01)
    records = []
    depth = len(runner.dst.layers)
    for i,sample in enumerate(batches(runner.tt,args.steps,args.long_tokens)):
        gpu_idle_for_us()
        t=time.monotonic()
        layers=[(i + j*depth//4)%depth for j in range(4)]
        record = update(runner,net,*sample,layers,optimizer,args.attention_weight)
        record.update(step=i+1,seconds=time.monotonic()-t)
        records.append(record)
        write_json(base/'updates.json',records)
        print('UPDATE',record,flush=True)
    out=base/'alignment.safetensors'
    save_file(net.state_dict(),str(out),metadata=dict(parent=parent,direction=args.direction))
    write_json(base/'fit.json',dict(steps=len(records),sha256=digest(out),
               long_updates=sum(r['target_tokens']>=16384 for r in records),
               max_tokens=max(r['target_tokens'] for r in records),
               peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    main()
