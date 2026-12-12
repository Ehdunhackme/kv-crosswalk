"""Inference with the frozen joint map and a small trainable alignment module."""

import torch
from safetensors.torch import load_file

from research.attention_fit import ROOT, init_runner
from research.checkpoint_archive import digest
from research.fused_map import project
from research.runtime import prefill
from research.soft_alignment import build_alignment, source_states
import json


class SoftTransfer:
    def __init__(self,direction,run='soft-v3'):
        runner,self.net,parent = init_runner(direction)
        self.runner = runner
        self.folder = ROOT / run / direction
        path = self.folder/'alignment.safetensors'
        cfg = json.loads((self.folder/'config.json').read_text())
        fit = json.loads((self.folder/'fit.json').read_text())
        if (cfg['arguments']['direction']!=direction or parent!=cfg['parent']
                or digest(path)!=fit['sha256']):
            raise ValueError('Parent or alignment checkpoint mismatch')
        self.net.load_state_dict(load_file(str(path)))
        self.net.eval()
        self.w = runner.weights['w'].bfloat16().contiguous()
        self.support = runner.weights['layer_support'].tolist()

    @torch.no_grad()
    def mapped(self,text,*,fused=True,check=False):
        r = self.runner
        alignment,src,ids = build_alignment(r,text,self.net)
        cache = prefill(r.src,r.sh+src,chunk=len(r.sh)+len(src),capture_pre_norm=True)
        h,n = len(r.th),len(ids)
        device = self.w.device
        pos = torch.arange(h,h+n,device=device)[None]
        cos,sin = (x[0].contiguous() for x in r.dst.decoder.rotary_emb(r.header,pos))
        prefix = r.header.new_empty((len(r.dst.layers),2,h+n,*r.header.shape[-2:]))
        prefix[:,:,:h] = r.header
        pooled = {}
        errors = []
        for i,layers in enumerate(self.support):
            for j in layers:
                if j not in pooled:
                    pooled[j] = alignment.pool(source_states(r,cache,j)).bfloat16()
            x = torch.cat([pooled[j] for j in layers],dim=-1)
            norm = getattr(r.dst.layers[i].self_attn,'k_norm',None)
            gain = norm.weight if norm is not None else None
            eps = norm.variance_epsilon if norm is not None else 0.
            sl = slice(2*i,2*i+2)
            args = x,self.w[sl],r.weights['b'][sl],cos,sin,gain,eps
            y = project(*args,fused=fused)
            prefix[i,:,h:] = y
            if check and fused:
                ref = project(*args,fused=False)
                errors.append((y.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-8))
        max_error = float(torch.stack(errors).max()) if errors else None
        if max_error is not None and not max_error<.001:
            raise ValueError(f'Projection failed numerical check: {max_error}')
        return prefix, ids, alignment.uncertainty, max_error
