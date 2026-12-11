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
        return prefill(self.src, tokens, chunk=chunk, capture_pre_norm=capture), spans
