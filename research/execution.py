"""Selectable prefill batching without changing fitted adapter parameters."""

from research.fast_runtime import FastTransfer
from research.runtime import prefill, tokenize


class ExecutionTransfer(FastTransfer):
    source_chunk = 1024

    def source_cache(self, text):
        ids, spans = tokenize(self.st, text)
        tokens = self.sh + ids
        capture = self.meta is not None and self.meta.get('key_normalization') == 'pre_norm'
        chunk = self.source_chunk or len(tokens)
        cache = prefill(self.src, tokens, chunk=chunk, capture_pre_norm=capture)
        if self.meta is not None and self.meta.get('token_identity'):
            cache._receiver_ids = self.tt.encode(text, add_special_tokens=False)
        return cache, spans

    def features(self, cache, source_spans, target_spans, layer, method=None):
        if self.meta.get('alignment') == 'overlap' or self.meta.get('token_identity') or self.meta.get('joint_kv') == 'true':
            if method is not None:
                raise ValueError('A token-feature adapter uses its fitted alignment')
            from research.token_features import features
            return features(self, cache, source_spans, target_spans, layer)
        return super().features(cache, source_spans, target_spans, layer, method)
