"""Preserve receiver token identity alongside contextual sender states."""

from bisect import bisect_left, bisect_right

import torch
from torch.nn import functional as F

from direct.pilot import rope
from research.runtime import group_rows, pool_groups


def overlap_rows(source, target):
    ends = [end for _, end in source]
    indices, weights, offsets = [], [], []
    for start, end in target:
        offsets.append(len(indices))
        first = bisect_right(ends, start)
        row = []
        for index in range(first, len(source)):
            left, right = source[index]
            if left >= end:
                break
            width = min(right, end) - max(left, start)
            if width > 0:
                row.append((index, width))
        if not row:
            row = [(min(bisect_left(ends, end), len(source) - 1), 1)]
        total = sum(width for _, width in row)
        indices.extend(index for index, _ in row)
        weights.extend(width / total for _, width in row)
    return indices, weights, offsets


def pool_overlap(x, rows):
    indices, weights, offsets = rows
    return torch.stack([F.embedding_bag(indices, stream, offsets, per_sample_weights=weights,
                                         mode='sum') for stream in x])


def join_streams(x):
    return torch.cat((x[0], x[1]), dim=-1)[None].expand(2, -1, -1)


def local_features(model, ids):
    layer = model.layers[0]
    hidden = layer.input_layernorm(model.decoder.embed_tokens(ids))
    attention = layer.self_attn
    # These keys precede both key normalization and positional rotation.
    return torch.stack((attention.k_proj(hidden), attention.v_proj(hidden)))


def features(runner, cache, source_spans, target_spans, layer):
    if not hasattr(cache, '_identity_source_features'):
        cache._identity_source_features = {}
        cache._identity_target_spans = target_spans
        if runner.meta.get('alignment', 'group') == 'overlap':
            indices, weights, offsets = overlap_rows(source_spans, target_spans)
            cache._identity_rows = (torch.tensor(indices, device=runner.src.device),
                                    torch.tensor(weights, dtype=torch.float32, device=runner.src.device),
                                    torch.tensor(offsets, device=runner.src.device))
        else:
            cache._identity_rows = group_rows(source_spans, target_spans, runner.src.device)
        if runner.meta.get('token_identity') == 'receiver_first_layer':
            ids = torch.tensor(cache._receiver_ids, device=runner.src.device)
            lookup = runner.weights.get('token_lookup')
            cache._identity_local = (lookup[:, ids] if lookup is not None else local_features(runner.dst, ids)).float()
    if cache._identity_target_spans is not target_spans:
        raise ValueError('Token features cannot be reused for another receiver sequence')
    parts = []
    for source_layer in runner.weights['layer_support'][layer].tolist():
        if source_layer not in cache._identity_source_features:
            stored = cache.layers[source_layer]
            if source_layer in getattr(cache, 'pre_norm_keys', {}):
                keys = cache.pre_norm_keys[source_layer][:, len(runner.sh):].float()
            else:
                keys = stored.keys[0, :, len(runner.sh):].transpose(0, 1).float()[None]
                keys = rope(runner.src, keys, len(runner.sh), True)
            values = stored.values[0, :, len(runner.sh):].transpose(0, 1).float()[None]
            raw = torch.cat((keys, values), dim=0).flatten(2)
            pool = pool_overlap if runner.meta.get('alignment', 'group') == 'overlap' else pool_groups
            cache._identity_source_features[source_layer] = pool(raw, cache._identity_rows)
        part = cache._identity_source_features[source_layer]
        parts.append(join_streams(part) if runner.meta.get('joint_kv') == 'true' else part)
    if runner.meta.get('token_identity') == 'receiver_first_layer':
        parts.append(cache._identity_local)
    return torch.cat(parts, dim=-1)
