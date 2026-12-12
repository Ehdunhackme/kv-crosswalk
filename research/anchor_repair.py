"""Refresh a small query-relevant region of a translated KV cache at its original positions."""

from collections import defaultdict
import re

import torch
from speculative_encoding.encode import cache_from_prefix


WORD = re.compile(r'\w+(?:[-./:]\w+)*', re.UNICODE)


def anchor(text, question):
    """Return a unique, high-specificity lexical match or abstain."""
    terms = {m.group().casefold() for m in WORD.finditer(question) if len(m.group()) >= 6}
    matches = defaultdict(list)
    for m in WORD.finditer(text):
        word = m.group().casefold()
        if word in terms:
            matches[word].append(m.span())
    spans = [v[0] for v in matches.values() if len(v) == 1]
    return max(spans, key=lambda s:(s[1]-s[0], -s[0]), default=None)


def window(offsets, span, budget=128):
    if span is None or len(offsets) <= budget:
        return None
    touched = [i for i,(a,b) in enumerate(offsets) if a < span[1] and b > span[0]]
    if not touched or touched[-1] - touched[0] + 1 > budget:
        return None
    start = min(len(offsets)-budget, max(0,touched[0]-budget//4,touched[-1]+1-budget))
    return start, start+budget


@torch.inference_mode()
def refresh(runner, prefix, document, question, budget=128):
    """Update the request-local prefix in place. Never reuse it for another query."""
    span = anchor(document, question)
    if span is None:
        return None
    encoded = runner.tt(document, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded['input_ids']
    if len(ids)+len(runner.th) != prefix.shape[2]:
        raise ValueError('Document and prefix lengths disagree')
    region = window(encoded['offset_mapping'],span,budget)
    if region is None:
        return None
    first,end = region
    offset = len(runner.th)+first
    cache = cache_from_prefix(runner.dst,prefix[:,:,:offset])
    tokens = torch.tensor(ids[first:end],device=runner.dst.device)
    runner.dst.forward(tokens,torch.arange(offset,offset+len(tokens),device=tokens.device),cache)
    for i,layer in enumerate(cache.layers):
        for kv,stream in enumerate((layer.keys,layer.values)):
            if stream.shape[2] != offset+len(tokens):
                raise ValueError('Cache position mismatch')
            prefix[i,kv,offset:offset+len(tokens)].copy_(stream[0,:,offset:].transpose(0,1))
    return region
