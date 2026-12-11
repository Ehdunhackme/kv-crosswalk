import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import torch
from speculative_encoding import prompts
from speculative_encoding.encode import cache_from_prefix

from bench.data import extend
from common import gpu_idle_for_us, write_json
from research.execution import ExecutionTransfer
from research.inference import native_protocol


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def native_first(model, tok, header, name, row):
    question = prompts.render_question(tok, row['question'], model=name, metric='free',
                                       max_tokens=128, sampling={'temperature': 0.0})
    ids = torch.tensor(header + tok.encode(row['doc'], add_special_tokens=False) + list(question.after_ids), device=model.device)
    hidden = model.forward(ids, torch.arange(len(ids), device=model.device), model.new_cache())
    return int(model.logits(hidden[-1:]).argmax())


def receiver_first(runner, prefix, question):
    query = prompts.render_question(runner.tt, question, model=runner.target_name, metric='free',
                                    max_tokens=128, sampling={'temperature': 0.0})
    seq = torch.tensor(query.after_ids, device=runner.dst.device)
    pos = torch.arange(prefix.shape[2], prefix.shape[2] + len(seq), device=seq.device)
    hidden = runner.dst.forward(seq, pos, cache_from_prefix(runner.dst, prefix))
    return int(runner.dst.logits(hidden[-1:]).argmax())


@torch.inference_mode()
def measure(runner, row, arms):
    results = {}
    for arm in arms:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if arm in ('target', 'source'):
            model, tok, header, name = (runner.dst, runner.tt, runner.th, runner.target_name) if arm == 'target' else (
                runner.src, runner.st, runner.sh, runner.source_name)
            start = sync_time()
            token = native_first(model, tok, header, name, row)
            milliseconds = 1000 * (sync_time() - start)
            results[arm] = dict(total_ms=milliseconds, first_token=token,
                                peak_bytes=torch.cuda.max_memory_allocated())
            continue
        original = runner.source_cache
        captured = {}

        def record(text):
            began = sync_time()
            cache, spans = original(text)
            elapsed = 1000 * (sync_time() - began)
            kv_bytes = sum(t.numel() * t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))
            extra_bytes = sum(t.numel() * t.element_size() for t in cache.pre_norm_keys.values())
            captured.update(cache=cache, spans=spans, milliseconds=elapsed,
                            native_source_bytes=kv_bytes, pre_norm_sidecar_bytes=extra_bytes)
            return cache, spans

        runner.source_cache = record
        try:
            start = sync_time()
            prefix = runner.mapped(row['doc'])
            mapped_at = sync_time()
            token = receiver_first(runner, prefix, row['question'])
            done = sync_time()
            results[arm] = dict(total_ms=1000 * (done - start), source_ms=captured['milliseconds'],
                                alignment_mapping_ms=1000 * (mapped_at - start) - captured['milliseconds'],
                                receiver_ms=1000 * (done - mapped_at), first_token=token,
                                payload_bytes=prefix.numel() * prefix.element_size(),
                                native_source_bytes=captured['native_source_bytes'],
                                pre_norm_sidecar_bytes=captured['pre_norm_sidecar_bytes'],
                                peak_bytes=torch.cuda.max_memory_allocated())
            del prefix
            # A handoff starts with source states, without previously aligned features.
            cache = captured['cache']
            for name in ('_crosswalk_features', '_crosswalk_groups', '_crosswalk_target_spans',
                         '_identity_source_features', '_identity_target_spans', '_identity_rows', '_identity_local'):
                if hasattr(cache, name):
                    delattr(cache, name)
            runner.source_cache = lambda text: (cache, captured['spans'])
            start = sync_time()
            prefix = runner.mapped(row['doc'])
            handoff_token = receiver_first(runner, prefix, row['question'])
            results[arm]['handoff_ms'] = 1000 * (sync_time() - start)
            if handoff_token != token:
                raise ValueError('Total path and cached-source handoff disagree')
            del prefix
        finally:
            runner.source_cache = original
            captured.clear()
            if 'cache' in locals():
                del cache
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lengths', type=int, nargs='+', default=[256, 512, 1024, 2048, 4096, 8192, 16384])
    parser.add_argument('--cases', type=int, default=16)
    parser.add_argument('--source-chunk', type=int, default=1024)
    parser.add_argument('--matmul-precision', choices=('highest', 'high'), default='highest')
    args = parser.parse_args()
    if args.source_chunk < 0:
        parser.error('--source-chunk must be nonnegative')
    torch.set_float32_matmul_precision(args.matmul_precision)
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(direction=args.direction, lengths=args.lengths, cases=args.cases,
                  adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  native='single full-prompt SDPA prefill', transfer='source prefill plus mapping and receiver suffix',
                  source_chunk=args.source_chunk, matmul_precision=args.matmul_precision,
                  native_protocol=native_protocol(),
                  code_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in
                               (Path(__file__), Path('research/runtime.py'), Path('research/fast_runtime.py'), Path('research/execution.py'), Path('research/token_features.py'))},
                  boundary='host text to greedy first token; tokenization included; no network or disk',
                  memory_scope='Peak allocated CUDA bytes with both models and the adapter resident; not a standalone native-serving footprint.',
                  handoff_requirement='Source cache includes captured pre-normalization keys when the source applies key normalization.',
                  seed=20261212)
    if (args.out / 'config.json').exists() and json.loads((args.out / 'config.json').read_text()) != config:
        raise ValueError('Changed timing configuration')
    write_json(args.out / 'config.json', config)
    gpu_idle_for_us()
    runner = ExecutionTransfer(args.direction)
    runner.source_chunk = args.source_chunk
    runner.adapter(args.adapter)
    dev = [json.loads(line) for line in Path('.cache/research-v2/dev.jsonl').open()]
    dev = [row for row in dev if len(runner.tt.encode(row['doc'], add_special_tokens=False)) < 140]
    train = [json.loads(line) for line in Path('.cache/research-v2/train.jsonl').open()]
    words = []
    seen = set()
    for row in train:
        if row['docid'] not in seen:
            words.extend(row['doc'].split())
            seen.add(row['docid'])
        if len(words) > max(args.lengths) * 3:
            break
    all_results = []
    for length in args.lengths:
        for index, original in enumerate(dev[:args.cases + 2]):
            gpu_idle_for_us()
            row = dict(original, doc=extend(original, words, length, index % 3, runner.tt))
            path = args.out / f'{length}-{index:03}.json'
            if index >= 2 and path.exists():
                all_results.append(json.loads(path.read_text()))
                continue
            arms = ['source', 'transfer', 'target']
            random.Random(20261212 + length + index).shuffle(arms)
            record = dict(length=length, case=original['docid'], position_band=index % 3,
                          source_tokens=len(runner.st.encode(row['doc'], add_special_tokens=False)),
                          target_tokens=len(runner.tt.encode(row['doc'], add_special_tokens=False)),
                          arms=measure(runner, row, arms))
            if index >= 2:
                write_json(path, record)
                all_results.append(record)
        print('TIMED', args.direction, length, flush=True)
    write_json(args.out / 'trials.json', all_results)


if __name__ == '__main__':
    main()
