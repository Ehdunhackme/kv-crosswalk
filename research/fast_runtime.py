"""Reuse aligned source layers that feed several receiver layers."""

import torch

from direct.pilot import rope
from research.runtime import Transfer, group_rows, pool_groups


class FastTransfer(Transfer):
    def features(self, cache, source_spans, target_spans, layer, method=None):
        if (method or self.meta['method']) != 'group':
            return super().features(cache, source_spans, target_spans, layer, method)
        if not hasattr(cache, '_crosswalk_features'):
            cache._crosswalk_features = {}
            cache._crosswalk_target_spans = target_spans
            cache._crosswalk_groups = group_rows(source_spans, target_spans, self.src.device)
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
                cache._crosswalk_features[source_layer] = pool_groups(raw, cache._crosswalk_groups)
            parts.append(cache._crosswalk_features[source_layer])
        return torch.cat(parts, dim=-1)
