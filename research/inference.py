"""Shared native inference protocol, independent of the fitted mapper."""

from hashlib import sha256
import inspect
from pathlib import Path

import torch
import transformers
from speculative_encoding import prompts
from speculative_encoding.models import CATALOG
from speculative_encoding.serving import hf_engine

from research.runtime import prefill, tensor_from_cache


def native_prefix(model, tokenizer, header, document):
    ids = header + tokenizer.encode(document, add_special_tokens=False)
    return tensor_from_cache(prefill(model, ids, chunk=1024))


def decode(model, tokenizer, name, prefix, question, limit):
    rendered = prompts.render_question(tokenizer, question, model=name, metric='free',
                                       max_tokens=limit, sampling={'temperature': 0.0})
    return hf_engine.answer_batch(model, tokenizer, prefix, None, [rendered], top_logprobs=0)[0]


def native_protocol():
    source = ''.join(inspect.getsource(f) for f in (prefill, tensor_from_cache, native_prefix, decode))
    return dict(functions_sha256=sha256(source.encode()).hexdigest(),
                prompts_sha256=sha256(Path(inspect.getfile(prompts)).read_bytes()).hexdigest(),
                decoder_sha256=sha256(Path(inspect.getfile(hf_engine)).read_bytes()).hexdigest(),
                torch=str(torch.__version__), transformers=transformers.__version__,
                models={name: dict(repository=CATALOG[name].hf_id, revision=CATALOG[name].revision)
                        for name in ('ministral3-8b', 'qwen3-14b')},
                matmul_precision=torch.get_float32_matmul_precision(),
                attention='sdpa', dtype='bfloat16', prefill_chunk=1024, greedy=True)
