"""Choose a bounded re-prefill region from question attention and alignment confidence."""

from dataclasses import dataclass
import re

import torch
from torch.nn import functional as F
from speculative_encoding import prompts
from speculative_encoding.encode import cache_from_prefix

from research.anchor_repair import WORD
from research.soft_alignment import query_probes, scores


@dataclass
class Decision:
    reason: str
    start: int = 0
    stop: int = 0
    mass: float = 0.
    ambiguity: float = 0.


def structured_spans(text, question, offsets):
    terms = {m.group().casefold() for m in WORD.finditer(question)
             if len(m.group())>=6 and (re.search(r'\w[-./:_]\w',m.group())
             or (any(c.isalpha() for c in m.group()) and any(c.isdigit() for c in m.group())))}
    found = {}
    for m in WORD.finditer(text):
        key = m.group().casefold()
        if key in terms:
            found[key] = m.span() if key not in found else None
    spans = []
    for span in found.values():
        if span:
            hits = [i for i,(l,r) in enumerate(offsets) if l < span[1] and r > span[0]]
            if hits:
                spans.append((hits[0],hits[-1]+1))
    return spans


def choose(attention, uncertainty, spans, budget=192):
    """Score candidate bands. Abstain on diffuse attention without a structured key."""
    n = attention.numel()
    if budget < 0 or uncertainty.shape != attention.shape or attention.ndim!=1:
        raise ValueError('Invalid repair input')
    cap = min(budget,n//4)
    if cap < 32:
        return Decision('short-or-disabled')
    if spans:
        # Attention resolves competing anchors. Broader keys need more room.
        a,b = max(spans,key=lambda s:float(attention[s[0]:min(n,s[1]+64)].sum()))
        if b-a > cap:
            return Decision('key-over-budget')
        mass = float(attention[a:min(n,b+64)].sum())
        ambiguity = float(uncertainty[a:b].mean())
        size = min(cap, 96 + 32*((b-a+15)//16-1) + 32*int(ambiguity>.14 or mass<.03))
        start = min(n-size, max(0,a-size//4,b-size))
        return Decision('structured',start,start+size,mass,ambiguity)
    # Only repair an unanchored region if attention concentrates where the
    # two tokenizations are also ambiguous. Ignore sink positions.
    width = min(64,cap)
    mass = F.avg_pool1d(attention[None,None,8:],width,stride=8)[0,0]*width
    risk = F.avg_pool1d((attention*uncertainty)[None,None,8:],width,stride=8)[0,0]*width
    j = int(risk.argmax())
    start = 8 + 8*j
    peak = float(mass[j])
    ambiguity = float(risk[j]) / max(1e-8,peak)
    if peak < .12 or ambiguity < .1:
        return Decision('diffuse',mass=peak,ambiguity=ambiguity)
    size = min(cap,width+32*int(peak>.25)+32*int(ambiguity>.25))
    start = min(n-size,max(0,start-(size-width)//2))
    return Decision('attention',start,start+size,peak,ambiguity)


@torch.no_grad()
def route(runner, prefix, text, question, uncertainty, budget=192):
    n = len(uncertainty)
    if n<128 or budget==0:
        return Decision('short-or-disabled')
    tok = runner.tt(text,add_special_tokens=False,return_offsets_mapping=True)
    h = len(runner.th)
    if len(tok['input_ids'])!=n or h+n!=prefix.shape[2]:
        raise ValueError('Token counts changed')
    spans = structured_spans(text,question,tok['offset_mapping'])
    model = runner.dst
    query = prompts.render_question(runner.tt,question,model=runner.target_name,
                                    metric='free',max_tokens=128,sampling={'temperature':0.0})
    suffix = list(query.after_ids)
    depth = len(model.layers)
    layers = [depth//3,2*depth//3,depth-2]
    indices = sorted(set([len(suffix)//3,2*len(suffix)//3,len(suffix)-1]))
    qs = query_probes(model,cache_from_prefix(model,prefix),suffix,h+n,layers,indices)
    attn = torch.stack([scores(qs[j],prefix[j,0,h:]).softmax(-1).mean((0,1)) for j in layers]).mean(0)
    return choose(attn,uncertainty,spans,budget)


@torch.no_grad()
def apply_decision(runner, prefix, ids, decision):
    """Update a request-local buffer. Unselected positions are left untouched."""
    a,b = decision.start,decision.stop
    if (a,b)==(0,0):
        return
    if not 0<=a<b<=len(ids) or prefix.shape[2]!=len(ids)+len(runner.th):
        raise ValueError('Invalid request-local window')
    start = len(runner.th)+a
    cache = cache_from_prefix(runner.dst,prefix[:,:,:start])
    tokens = torch.tensor(ids[a:b],device=prefix.device)
    runner.dst.forward(tokens,torch.arange(start,start+len(tokens),device=prefix.device),cache)
    for i,layer in enumerate(cache.layers):
        for stream,kv in enumerate((layer.keys,layer.values)):
            prefix[i,stream,start:start+len(tokens)].copy_(kv[0,:,start:].transpose(0,1))
