"""Memory-bounded cache transfer for full documents in either direction."""

from bisect import bisect_right

import torch
from safetensors import safe_open
from speculative_encoding import prompts
from speculative_encoding.encode import cache_from_prefix
from speculative_encoding.models import CATALOG, load_model
from speculative_encoding.serving.hf_engine import answer_batch

from direct.handoff import read_packet
from direct.pilot import rope
from direct.study import aligned
from direct.lexical import lexical_rows


def tokenize(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded['offset_mapping']
    boundaries = [0]
    for character in text:
        boundaries.append(boundaries[-1] + len(character.encode('utf-8')))
    # Byte fallback may produce several tokens with the same character offsets.
    # Keep those tokens and their shared span. Whitespace gaps belong to the next token.
    spans = []
    end_before = 0
    for start, end in offsets:
        if not 0 <= start <= end <= len(text) or end < end_before:
            raise ValueError('Nonmonotonic tokenizer offsets')
        start = min(start, end_before)
        spans.append((boundaries[start], boundaries[end]))
        end_before = end
    if spans and end_before < len(text):
        spans[-1] = (spans[-1][0], boundaries[-1])
    if not spans and text:
        raise ValueError('Tokenizer produced no tokens')
    return encoded['input_ids'], spans


def prefill(model, ids, chunk=1024, capture_pre_norm=False):
    cache = model.new_cache()
    captured, hooks = {}, []
    if capture_pre_norm:
        for index, layer in enumerate(model.layers):
            norm = getattr(layer.self_attn, 'k_norm', None)
            if norm is not None:
                captured[index] = []
                def record(module, inputs, index=index):
                    captured[index].append(inputs[0].detach())
                hooks.append(norm.register_forward_pre_hook(record))
    try:
        for start in range(0, len(ids), chunk):
            tokens = torch.tensor(ids[start:start + chunk], device=model.device)
            positions = torch.arange(start, start + len(tokens), device=model.device)
            model.forward(tokens, positions, cache)
    finally:
        for hook in hooks:
            hook.remove()
    cache.pre_norm_keys = {index: torch.cat(chunks, dim=1) for index, chunks in captured.items()}
    return cache


def tensor_from_cache(cache):
    return torch.stack([
        torch.stack((layer.keys[0].transpose(0, 1), layer.values[0].transpose(0, 1)))
        for layer in cache.layers
    ])


def group_rows(source, target, device):
    common = sorted({0, *[end for _, end in source]} & {0, *[end for _, end in target]})
    starts = []
    stops = []
    source_ends = [end for _, end in source]
    for _, end in target:
        group = max(0, bisect_right(common, end - 1) - 1)
        left, right = common[group:group + 2]
        starts.append(bisect_right(source_ends, left))
        stops.append(bisect_right(source_ends, right))
    return torch.tensor(starts, device=device), torch.tensor(stops, device=device)


def pool_groups(x, indices):
    starts, stops = indices
    sums = torch.cat((torch.zeros_like(x[:, :1]), x.cumsum(1)), dim=1)
    return (sums[:, stops] - sums[:, starts]) / (stops - starts).clamp_min(1)[None, :, None]


class Transfer:
    def __init__(self, direction):
        names = ('ministral3-8b', 'qwen3-14b')
        self.source_name, self.target_name = names if direction == 'forward' else names[::-1]
        self.src, self.st = load_model(self.source_name, device='cuda', check=False)
        self.dst, self.tt = load_model(self.target_name, device='cuda', check=False)
        self.sh = self.st.encode(prompts.chat_layout(self.st, 'system').header, add_special_tokens=False)
        self.th = self.tt.encode(prompts.chat_layout(self.tt, 'system').header, add_special_tokens=False)
        self.header = tensor_from_cache(prefill(self.dst, self.th))
        self.meta = None
        self.weights = None

    def adapter(self, path):
        with safe_open(path, framework='pt', device='cpu') as file:
            kind = file.metadata().get('format')
        if kind not in ('kv-crosswalk-adapter-v1', 'kv-crosswalk-adapter-v2'):
            raise ValueError('Unsupported adapter format')
        meta, weights = read_packet(path, kind)
        if (meta['source'], meta['target']) != (self.source_name, self.target_name):
            raise ValueError('Adapter direction mismatch')
        for role in ('source', 'target'):
            if meta[role + '_revision'] != CATALOG[meta[role]].revision:
                raise ValueError('Adapter model revision mismatch')
        self.meta = meta
        self.weights = {key: value.to(self.src.device) for key, value in weights.items()}

    def source_cache(self, text):
        ids, spans = tokenize(self.st, text)
        capture = self.meta is not None and self.meta.get('key_normalization') == 'pre_norm'
        return prefill(self.src, self.sh + ids, capture_pre_norm=capture), spans

    def features(self, cache, source_spans, target_spans, layer, method=None):
        weights = self.weights
        stream = 2 * layer
        support = weights.get('layer_support')
        source_layers = support[layer].tolist() if support is not None else [int(weights['streams'][stream]) // 2]
        parts = []
        for source_layer in source_layers:
            stored = cache.layers[source_layer]
            values = stored.values[0, :, len(self.sh):].transpose(0, 1).float()[None]
            if source_layer in getattr(cache, 'pre_norm_keys', {}):
                keys = cache.pre_norm_keys[source_layer][:, len(self.sh):].float()
            else:
                keys = stored.keys[0, :, len(self.sh):].transpose(0, 1).float()[None]
                keys = rope(self.src, keys, len(self.sh), True)
            parts.append(torch.cat((keys, values), dim=0).flatten(2))
        x = torch.cat(parts, dim=-1)
        method = method or self.meta['method']
        if method == 'group':
            features = pool_groups(x, group_rows(source_spans, target_spans, x.device))
        else:
            features = aligned(method, x, source_spans, target_spans, weights['theta'][stream:stream + 2])
        if 'lexical_mode' in self.meta:
            value0 = cache.layers[0].values[0, :, len(self.sh):].transpose(0, 1).float().flatten(1)
            lexical = lexical_rows(torch.stack((value0, value0)), source_spans,
                                   target_spans, self.meta['lexical_mode'])
            features = torch.cat((features, lexical[None] * weights['lexical_scale'][stream:stream + 2]), -1)
        return features

    def normalize_keys(self, keys, layer):
        norm = getattr(self.dst.layers[layer].self_attn, 'k_norm', None)
        if norm is None:
            return keys
        if self.meta.get('key_normalization') == 'pre_norm':
            return norm(keys)
        weight = norm.weight.float()
        unit = keys / torch.where(weight.abs() > 1e-8, weight, torch.ones_like(weight))
        return unit * unit.square().mean(-1, keepdim=True).clamp_min(1e-8).rsqrt() * weight

    def mapped(self, text, *, sink=0, key_scale=1.0, method=None):
        target_ids, target_spans = tokenize(self.tt, text)
        source_ids = self.st.encode(text, add_special_tokens=False)
        for model, ids, head in ((self.src, source_ids, self.sh), (self.dst, target_ids, self.th)):
            maximum = int(model.config.max_position_embeddings)
            if len(ids) + len(head) >= maximum:
                raise ValueError(f'{model.name} context {len(ids)} exceeds configured window {maximum}')
        cache, source_spans = self.source_cache(text)
        payload = []
        for layer in range(len(self.dst.layers)):
            stream = 2 * layer
            features = self.features(cache, source_spans, target_spans, layer, method)
            y = features @ self.weights['w'][stream:stream + 2] + self.weights['b'][stream:stream + 2]
            y = y.reshape(2, len(target_spans), *self.header.shape[-2:])
            if self.meta.get('key_normalization') in ('receiver', 'pre_norm'):
                y = torch.stack((self.normalize_keys(y[0], layer), y[1]))
            keys = rope(self.dst, y[0:1] * key_scale, len(self.th), False)[0]
            payload.append(torch.stack((keys, y[1])).to(self.dst.dtype))
        del cache
        result = torch.cat((self.header, torch.stack(payload)), dim=2)
        if sink:
            count = min(sink, len(target_ids))
            native = tensor_from_cache(prefill(self.dst, self.th + target_ids[:count]))
            result[:, :, :len(self.th) + count] = native
        return result

    def generate(self, row, *, arm='transfer', sink=0, tail=0, key_scale=1.0, max_tokens=128):
        model, tok, name, header = (self.src, self.st, self.source_name, self.sh) if arm == 'source' else (
            self.dst, self.tt, self.target_name, self.th)
        question = prompts.render_question(tok, row['question'], model=name, metric='free',
                                           max_tokens=max_tokens, sampling={'temperature': 0.0})
        if arm == 'transfer':
            prefix = self.mapped(row['doc'], sink=sink, key_scale=key_scale)
            if tail:
                document_ids = self.tt.encode(row['doc'], add_special_tokens=False)
                count = min(tail, len(document_ids))
                start = prefix.shape[2] - count
                cache = cache_from_prefix(self.dst, prefix[:, :, :start])
                ids = torch.tensor(document_ids[-count:], device=self.dst.device)
                self.dst.forward(ids, torch.arange(start, start + count, device=ids.device), cache)
                prefix = tensor_from_cache(cache)
        else:
            ids = header + ([] if arm == 'empty' else tok.encode(row['doc'], add_special_tokens=False))
            prefix = tensor_from_cache(prefill(model, ids))
        return answer_batch(model, tok, prefix, None, [question])[0]
