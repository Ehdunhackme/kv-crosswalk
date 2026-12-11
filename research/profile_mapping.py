"""Operator attribution on training text; profiler durations are not latency claims."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from common import gpu_idle_for_us, write_json
from research.execution import ExecutionTransfer
from research.train import clip


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--length', type=int, default=16384)
    args = parser.parse_args()
    gpu_idle_for_us()
    torch.set_float32_matmul_precision('high')
    runner = ExecutionTransfer(args.direction)
    runner.source_chunk = 0
    runner.adapter(args.adapter)
    documents, seen = [], set()
    for line in Path('.cache/research-v2/train.jsonl').open():
        row = json.loads(line)
        if row['docid'] in seen:
            continue
        seen.add(row['docid'])
        documents.append(row['doc'])
        if len(runner.tt.encode('\n\n'.join(documents), add_special_tokens=False)) >= args.length:
            break
    text = clip('\n\n'.join(documents), runner.tt, args.length)
    original_source, original_features = runner.source_cache, runner.features

    def source(*a, **kw):
        with record_function('crosswalk_source_prefill'):
            return original_source(*a, **kw)

    def features(*a, **kw):
        with record_function('crosswalk_aligned_features'):
            return original_features(*a, **kw)

    runner.source_cache, runner.features = source, features
    warmup = runner.mapped(text)
    torch.cuda.synchronize()
    del warmup
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with record_function('crosswalk_total_mapping'):
            prefix = runner.mapped(text)
            torch.cuda.synchronize()
    args.out.mkdir(parents=True, exist_ok=True)
    averages = prof.key_averages()
    (args.out / 'operators.txt').write_text(averages.table(sort_by='self_cuda_time_total', row_limit=40))
    events = []
    for event in averages:
        events.append(dict(operator=event.key, calls=event.count, cpu_us=event.cpu_time_total,
                           self_cpu_us=event.self_cpu_time_total, device_us=event.device_time_total,
                           self_device_us=event.self_device_time_total))
    write_json(args.out / 'operators.json', events)
    write_json(args.out / 'config.json', dict(direction=args.direction,
               adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
               document_sha256=sha256(text.encode()).hexdigest(),
               source_tokens=len(runner.st.encode(text, add_special_tokens=False)),
               target_tokens=len(runner.tt.encode(text, add_special_tokens=False)),
               device=torch.cuda.get_device_name(), torch=str(torch.__version__),
               payload_bytes=prefix.numel() * prefix.element_size(),
               use='Profiler operator attribution on training documents, not a latency benchmark.'))
    print(averages.table(sort_by='self_cuda_time_total', row_limit=20), flush=True)


if __name__ == '__main__':
    main()
