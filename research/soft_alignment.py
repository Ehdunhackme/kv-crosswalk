"""A local receiver-to-sender attention layer shared across cache layers."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from direct.pilot import rope
from research.runtime import group_rows, tokenize


@dataclass
class Alignment:
    index: torch.Tensor
    weights: torch.Tensor
    uncertainty: torch.Tensor

    def pool(self, source):
        # Per-sample gradients flow to the attention probabilities, not the LMs.
        return F.embedding_bag(self.index, source, mode='sum', per_sample_weights=self.weights)


def neighborhoods(source, target, device):
    """Include every source token in the shared group and one on each side."""
    if not source or not target or source[-1][1] != target[-1][1]:
        raise ValueError('Expected two nonempty tokenizations of the same bytes')
    begin, end = group_rows(source, target, 'cpu')
    width = int((end - begin).max()) + 2
    if width > 256 or (end <= begin).any():
        raise ValueError('Invalid or unusually large shared group')
    start, stop = begin.to(device)[:, None], end.to(device)[:, None]
    j = start - 1 + torch.arange(width, device=device)
    valid = (j >= 0) & (j < len(source)) & (j <= stop)
    group = ((j >= start) & (j < stop)).float() / (stop - start)
    idx = j.clamp(0, len(source)-1)
    left, right = torch.tensor(source, device=device)[idx].unbind(-1)
    a, b = torch.tensor(target, device=device)[:, None].unbind(-1)
    overlap = (torch.minimum(right, b) - torch.maximum(left, a)).clamp_min(0)
    coverage = overlap.float() / (b-a).clamp_min(1)
    return idx, valid, group, coverage


class CrossAlign(nn.Module):
    def __init__(self, src_dim, dst_dim, rank=32):
        super().__init__()
        self.query = nn.Linear(dst_dim, rank, bias=False)
        self.key = nn.Linear(src_dim, rank, bias=False)
        self.gate = nn.Linear(dst_dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.5)
        self.overlap = nn.Parameter(torch.tensor(2.0))

    def forward(self, src, dst, layout):
        idx, valid, group, coverage = layout
        src = F.layer_norm(src.float(), (src.shape[-1],))
        dst = F.layer_norm(dst.float(), (dst.shape[-1],))
        q = F.normalize(self.query(dst), dim=-1)
        k = F.normalize(self.key(src), dim=-1)
        logits = (q[:, None] * k[idx]).sum(-1) * math.sqrt(q.shape[1])
        probs = (logits + self.overlap * coverage).masked_fill(~valid, -torch.inf).softmax(-1)
        weights = torch.lerp(group, probs, self.gate(dst).sigmoid())
        return Alignment(idx, weights, 1 - weights.amax(-1))


def build_alignment(runner, text, network):
    src_ids, ss = tokenize(runner.st, text)
    dst_ids, ts = tokenize(runner.tt, text)
    device = runner.src.device
    for model, ids, header in ((runner.src,src_ids,runner.sh), (runner.dst,dst_ids,runner.th)):
        if len(ids) + len(header) >= model.config.max_position_embeddings:
            raise ValueError('Context limit exceeded')
    layout = neighborhoods(ss, ts, device)
    with torch.no_grad():
        src = runner.src.decoder.embed_tokens(torch.tensor(src_ids, device=device))
        dst = runner.dst.decoder.embed_tokens(torch.tensor(dst_ids, device=device))
    return network(src, dst, layout), src_ids, dst_ids


def source_states(runner, cache, layer):
    stored = cache.layers[layer]
    h = len(runner.sh)
    if layer in cache.pre_norm_keys:
        k = cache.pre_norm_keys[layer][0,h:].float()
    else:
        k = stored.keys[0,:,h:].transpose(0,1).float()
        k = rope(runner.src, k[None], h, True)[0]
    v = stored.values[0,:,h:].transpose(0,1).float()
    return torch.cat((k.flatten(1),v.flatten(1)), dim=-1)


def query_probes(model, cache, suffix, start, layers, select):
    """Capture post-RoPE query vectors from the actual suffix forward."""
    probes, handles = {}, []
    tokens = torch.tensor(suffix, device=model.device)
    pos = torch.arange(start, start + len(tokens), device=model.device)
    def capture(layer):
        def hook(attn, args, kwargs):
            hidden = kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
            x = hidden[:,select]
            q = attn.q_proj(x).view(1,len(select),-1,attn.head_dim)
            if hasattr(attn, 'q_norm'):
                q = attn.q_norm(q)
            cos,sin = (t[:,select,None,:] for t in kwargs['position_embeddings'])
            lo,hi = q.chunk(2,dim=-1)
            q = q*cos + torch.cat((-hi,lo),dim=-1)*sin
            cfg = model.config.rope_parameters
            if 'llama_4_scaling_beta' in cfg:
                from transformers.models.ministral3.modeling_ministral3 import get_llama_4_attn_scale
                scale = get_llama_4_attn_scale(pos[None,select],cfg['llama_4_scaling_beta'],
                                               cfg['original_max_position_embeddings'])
                q = q * scale.transpose(1,2).to(q.dtype)
            probes[layer] = q[0].float() * attn.scaling
        return hook
    try:
        for layer in layers:
            module = model.layers[layer].self_attn
            handles.append(module.register_forward_pre_hook(capture(layer),with_kwargs=True))
        model.forward(tokens,pos,cache)
    finally:
        for handle in handles:
            handle.remove()
    return probes


def scores(q, keys):
    """Group query heads as in GQA. Normalize over document positions only."""
    n,kv,width = keys.shape
    queries = q.view(q.shape[0],kv,-1,width).transpose(0,1).reshape(kv,-1,width)
    return torch.bmm(queries,keys.float().permute(1,2,0))


def attention_loss(q, native_k, native_v, pred_k, pred_v):
    teacher = scores(q, native_k).softmax(-1)
    logp = scores(q, pred_k).log_softmax(-1)
    kl = F.kl_div(logp,teacher,reduction='none').sum(-1).mean()
    native = torch.bmm(teacher,native_v.transpose(0,1).float())
    student = torch.bmm(logp.exp(),pred_v.transpose(0,1).float())
    context = (student-native).square().mean()/native.square().mean().clamp_min(1e-6)
    return kl, context
