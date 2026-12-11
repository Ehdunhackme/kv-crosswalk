"""Private-development ablations for low-cost native cache information."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from bench.scoring import score
from common import gpu_idle_for_us, write_json
from direct.pilot import rope
from research.fast_runtime import FastTransfer
from research.runtime import prefill
from research.train import balanced


def first_layer(model, ids):
    layer = model.layers[0]
    hidden = layer.input_layernorm(model.decoder.embed_tokens(ids))
    attention = layer.self_attn
    keys = attention.k_proj(hidden).reshape(len(ids), -1, attention.head_dim)
    norm = getattr(attention, 'k_norm', None)
    if norm is not None:
        keys = norm(keys)
    values = attention.v_proj(hidden).reshape_as(keys)
    return torch.stack((keys, values))


class AnchoredTransfer(FastTransfer):
    anchor = False

    def mapped(self, text, **kwargs):
        prefix = super().mapped(text, **kwargs)
        if self.anchor:
            ids = torch.tensor(self.tt.encode(text, add_special_tokens=False), device=self.dst.device)
            first = first_layer(self.dst, ids)
            first[0] = rope(self.dst, first[0:1].float(), len(self.th), False)[0].to(first.dtype)
            prefix[0, :, len(self.th):] = first
        return prefix


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--run', default='prenorm-kl-01')
    parser.add_argument('--start', type=int, default=32)
    parser.add_argument('--count', type=int, default=64)
    args = parser.parse_args()
    gpu_idle_for_us()
    root = Path('results/research-v2') / args.run / args.direction
    out = root / f'repair-{args.start}-{args.count}'
    out.mkdir(parents=True, exist_ok=True)
    runner = AnchoredTransfer(args.direction)
    runner.adapter(root / 'best.safetensors')
    rows = balanced([json.loads(line) for line in Path('.cache/research-v2/dev.jsonl').open()])[args.start:args.start + args.count]
    ids = runner.th + runner.tt.encode(rows[0]['doc'], add_special_tokens=False)
    native = prefill(runner.dst, ids)
    expected = torch.stack((native.layers[0].keys[0].transpose(0, 1), native.layers[0].values[0].transpose(0, 1)))
    projected = first_layer(runner.dst, torch.tensor(ids, device=runner.dst.device))
    projected[0] = rope(runner.dst, projected[0:1].float(), 0, False)[0].to(projected.dtype)
    relative = float((projected.float() - expected.float()).norm() / expected.float().norm())
    if relative > .01:
        raise ValueError(f'First-layer construction does not match native cache: {relative}')
    write_json(out / 'control.json', dict(first_layer_relative_error=relative,
               note='Same native first-layer projection; BF16 GEMM shapes can produce numerical differences.'))
    del native, expected, projected
    variants = [('plain', 'transfer', False, 0, 0), ('layer0', 'transfer', True, 0, 0),
                ('sink-tail128', 'transfer', False, 4, 128), ('layer0-tail128', 'transfer', True, 4, 128),
                ('native', 'target', False, 0, 0)]
    scores = defaultdict(list)
    for label, arm, anchor, sink, tail in variants:
        runner.anchor = anchor
        for index, row in enumerate(rows):
            gpu_idle_for_us()
            path = out / f'{label}-{index:03}.json'
            if path.exists():
                record = json.loads(path.read_text())
            else:
                answer = runner.generate(row, arm=arm, sink=sink, tail=tail, max_tokens=128)
                task = 'quality' if row['origin'] == 'quality-train' else 'hotpot'
                record = dict(docid=row['docid'], article=row['article'], origin=row['origin'],
                              score=score(task, answer['text'], [row['answer']]),
                              text=answer['text'], answer=row['answer'], variant=label)
                write_json(path, record)
            scores[label + '/' + row['origin']].append(record['score'])
        print('REPAIR', label, flush=True)
    write_json(out / 'summary.json', {name: dict(n=len(values), score=sum(values) / len(values)) for name, values in scores.items()})


if __name__ == '__main__':
    main()
