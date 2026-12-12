"""Validate a portable packet with separate sender and receiver processes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def parser():
    result = argparse.ArgumentParser()
    result.add_argument('--adapter', type=Path, required=True)
    result.add_argument('--document', type=Path, default=Path('examples/manifest.txt'))
    result.add_argument('--question', default='What is the confirmation ID for the North depot? Reply with only the exact ID, preserving the case and hyphens.')
    result.add_argument('--out', type=Path, required=True)
    result.add_argument('--stage', choices=('sender', 'receiver', 'reference'))
    result.add_argument('--backend', choices=('cumsum', 'segments'), default='cumsum')
    return result


def stage(args):
    import torch
    from common import gpu_idle_for_us, write_json
    from direct.handoff import answer, read_packet

    gpu_idle_for_us()
    torch.set_float32_matmul_precision('high')
    packet = args.out / 'cache.safetensors'
    with torch.inference_mode():
        if args.stage == 'sender':
            if args.backend == 'segments':
                from research.segmented import pack
            else:
                from research.portable import pack
            pack(SimpleNamespace(adapter=args.adapter, document=args.document, out=packet,
                                 source_chunk=0, matmul_precision='high'))
        elif args.stage == 'receiver':
            answer(SimpleNamespace(cache=packet, question=args.question, max_tokens=128,
                                   json=args.out / 'receiver.json'))
        else:
            from safetensors import safe_open
            from research.execution import ExecutionTransfer
            from research.segment_runtime import SegmentTransfer
            from research.inference import decode

            with safe_open(args.adapter, framework='pt', device='cpu') as file:
                metadata = file.metadata()
            direction = 'forward' if metadata['source'] == 'ministral3-8b' else 'reverse'
            runner = (SegmentTransfer if args.backend == 'segments' else ExecutionTransfer)(direction)
            runner.source_chunk = 0
            runner.adapter(args.adapter)
            expected = runner.mapped(args.document.read_text(encoding='utf-8'))
            _, tensors = read_packet(packet, 'kv-crosswalk-cache-v1')
            actual = tensors['kv'].to(expected.device)
            if actual.shape != expected.shape:
                raise ValueError('Portable cache has a different shape')
            error_sum, reference_sum = 0., 0.
            for left, right in zip(actual, expected):
                left, right = left.float(), right.float()
                error_sum += float((left - right).square().sum())
                reference_sum += float(right.square().sum())
            relative = (error_sum / max(reference_sum, 1e-30)) ** .5
            native_receiver = decode(runner.dst, runner.tt, runner.target_name, expected, args.question, 128)
            received = json.loads((args.out / 'receiver.json').read_text())
            matched = received['text'] == native_receiver['text']
            record = dict(relative_cache_error=relative, bitwise_equal=bool(torch.equal(actual, expected)),
                          reference_answer=native_receiver['text'], same_answer=matched,
                          receiver_trace=received['receiver_forward_lengths'],
                          question_tokens=received['question_tokens'], prefix_tokens=received['prefix_tokens'],
                          source_only_packet=True, receiver_only_decode=True,
                          mapping_backend=args.backend,
                          protocol='Separate sender and receiver processes. Reference loads both models only for verification.')
            write_json(args.out / 'reference.json', record)
            if relative > 1e-5 or not matched:
                raise ValueError('Portable process control did not match its two-model reference')
            print(json.dumps(record), flush=True)


def main():
    args = parser().parse_args()
    if args.stage:
        stage(args)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    tracked = [Path('research') / (name + '.py') for name in ('handoff_control', 'portable', 'runtime',
               'execution', 'fast_runtime', 'token_features', 'inference')]
    tracked.append(Path('direct/handoff.py'))
    if args.backend == 'segments':
        tracked += [Path('research/segmented.py'), Path('research/segment_runtime.py')]
    config = dict(adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
                  document_sha256=sha256(args.document.read_bytes()).hexdigest(), question=args.question,
                  code_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in tracked},
                  source_chunk=0, matmul_precision='high', max_tokens=128, backend=args.backend)
    configuration = args.out / 'config.json'
    if configuration.exists() and json.loads(configuration.read_text()) != config:
        raise ValueError('Portable control configuration changed')
    configuration.write_text(json.dumps(config, indent=2) + '\n')
    (args.out / 'complete.json').unlink(missing_ok=True)
    for name in ('sender', 'receiver', 'reference'):
        command = [sys.executable, '-u', '-m', 'research.handoff_control', '--stage', name,
                   '--adapter', str(args.adapter), '--document', str(args.document),
                   '--question', args.question, '--out', str(args.out), '--backend', args.backend]
        print('HANDOFF', name, flush=True)
        with (args.out / (name + '.log')).open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json.loads((args.out / 'reference.json').read_text())
    (args.out / 'complete.json').write_text(json.dumps(dict(complete=True, **result), indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
