"""Run direct group reductions with the otherwise frozen inference protocol."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

from common import gpu_idle_for_us, write_json
from direct.handoff import save_packet
from research import evaluate, timing
from research.portable import Sender
from research.segment_runtime import SegmentTransfer


class SegmentEvaluator(SegmentTransfer, evaluate.Evaluator):
    """Reuse the evaluator's cache lifecycle and decoding with direct pooling."""


class SegmentSender(SegmentTransfer, Sender):
    """Keep the portable source-only loader and replace only its group pooling."""


def check_adapter(path):
    with safe_open(path, framework='pt', device='cpu') as file:
        metadata = file.metadata()
    if (metadata.get('method') != 'group' or metadata.get('alignment', 'group') != 'group'
            or metadata.get('token_identity')):
        raise ValueError('The segmented runner supports grouped separate-K/V and joint-K/V adapters')


@torch.inference_mode()
def pack(args):
    check_adapter(args.adapter)
    torch.set_float32_matmul_precision(args.matmul_precision)
    sender = SegmentSender(args.adapter)
    sender.source_chunk = args.source_chunk
    text = args.document.read_text(encoding='utf-8')
    prefix = sender.mapped(text)
    metadata = dict(format='kv-crosswalk-cache-v1', target=sender.target_name,
                    target_revision=sender.meta['target_revision'], mapping_backend='segments',
                    adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
                    document_sha256=sha256(text.encode()).hexdigest())
    save_packet(args.out, {'kv': prefix}, metadata)
    print(json.dumps(dict(cache=str(args.out), source_model=sender.source_name,
        receiver_weights_loaded=False, mapping_backend='segments', prefix_tokens=prefix.shape[2],
        payload_bytes=prefix.numel() * prefix.element_size(),
        source_chunk=args.source_chunk, matmul_precision=args.matmul_precision,
        peak_cuda_bytes=torch.cuda.max_memory_allocated())), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('evaluate', 'timing', 'pack'))
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--document', type=Path)
    parser.add_argument('--source-chunk', type=int, default=0)
    parser.add_argument('--matmul-precision', choices=('highest', 'high'), default='high')
    args, _ = parser.parse_known_args()
    check_adapter(args.adapter)
    forwarded = sys.argv[2:]
    if args.operation == 'pack':
        if args.document is None or args.source_chunk < 0:
            parser.error('Packing requires --document and a nonnegative --source-chunk')
        gpu_idle_for_us()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pack(args)
        tracked = [Path('research') / (name + '.py') for name in
                   ('segmented', 'segment_runtime', 'portable', 'runtime', 'execution', 'fast_runtime', 'token_features')]
        write_json(args.out.with_suffix(args.out.suffix + '.backend.json'), dict(
            backend='segments', arguments=forwarded, packet_sha256=sha256(args.out.read_bytes()).hexdigest(),
            code_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in tracked}))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    spec = args.out / 'backend-spec.json'
    tracked = [Path('research') / (name + '.py') for name in
               ('segmented', 'segment_runtime', 'evaluate', 'timing', 'worker', 'runtime',
                'execution', 'fast_runtime', 'token_features', 'portable', 'inference')]
    record = dict(backend='segments', operation=args.operation, arguments=forwarded,
        adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
        code_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in tracked},
        protocol='The standard evaluator or timer with a SegmentTransfer factory. Decoding, scoring, native inference and cache reuse are unchanged. Direct group means replace prefix-sum differences.')
    if spec.exists():
        if json.loads(spec.read_text()) != record:
            raise ValueError('Segmented execution specification changed')
    elif (args.out / 'config.json').exists():
        raise ValueError('Use a new output directory when changing the pooling backend')
    write_json(spec, record)
    module = evaluate if args.operation == 'evaluate' else timing
    name = 'Evaluator' if args.operation == 'evaluate' else 'ExecutionTransfer'
    original, original_argv = getattr(module, name), sys.argv
    # An explicit factory override keeps ongoing fits and native baselines on
    # their recorded source hashes. This wrapper has a separate hashed spec.
    try:
        setattr(module, name, SegmentEvaluator if args.operation == 'evaluate' else SegmentTransfer)
        sys.argv = [str(Path(module.__file__)), *forwarded]
        module.main()
    finally:
        setattr(module, name, original)
        sys.argv = original_argv


if __name__ == '__main__':
    main()
