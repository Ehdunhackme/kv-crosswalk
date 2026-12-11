"""Compute shared-boundary means directly, without a document-wide prefix sum."""

import torch
from torch.nn import functional as F

from direct.pilot import rope
from research.execution import ExecutionTransfer
from research.runtime import group_rows
from research.token_features import join_streams


def group_bags(source, target, device):
    starts, stops = group_rows(source, target, 'cpu')
    indices, offsets = [], []
    for start, stop in zip(starts.tolist(), stops.tolist()):
        if stop <= start:
            raise ValueError('Empty shared-boundary source group')
        offsets.append(len(indices))
        indices.extend(range(start, stop))
    return (torch.tensor(indices, dtype=torch.long, device=device),
            torch.tensor(offsets, dtype=torch.long, device=device))


def pool_bags(x, rows):
    indices, offsets = rows
    return torch.stack([F.embedding_bag(indices, stream, offsets, mode='mean') for stream in x])


class SegmentTransfer(ExecutionTransfer):
    segment_enabled = True

    def features(self, cache, source_spans, target_spans, layer, method=None):
        if (not self.segment_enabled or (method or self.meta['method']) != 'group'
                or self.meta.get('alignment') == 'overlap' or self.meta.get('token_identity')):
            return super().features(cache, source_spans, target_spans, layer, method)
        if not hasattr(cache, '_crosswalk_features'):
            cache._crosswalk_features = {}
            cache._crosswalk_target_spans = target_spans
            cache._crosswalk_groups = group_bags(source_spans, target_spans, self.src.device)
        if cache._crosswalk_target_spans is not target_spans:
            raise ValueError('A feature cache cannot be reused for different target offsets')
        parts = []
        for source_layer in self.weights['layer_support'][layer].tolist():
            if source_layer not in cache._crosswalk_features:
                stored = cache.layers[source_layer]
                if source_layer in getattr(cache, 'pre_norm_keys', {}):
                    keys = cache.pre_norm_keys[source_layer][:, len(self.sh):].float()
                else:
                    keys = stored.keys[0, :, len(self.sh):].transpose(0, 1).float()[None]
                    keys = rope(self.src, keys, len(self.sh), True)
                values = stored.values[0, :, len(self.sh):].transpose(0, 1).float()[None]
                raw = torch.cat((keys, values), dim=0).flatten(2)
                cache._crosswalk_features[source_layer] = pool_bags(raw, cache._crosswalk_groups)
            part = cache._crosswalk_features[source_layer]
            parts.append(join_streams(part) if self.meta.get('joint_kv') == 'true' else part)
        return torch.cat(parts, dim=-1)
