import argparse
import json
from pathlib import Path

import torch
from speculative_encoding import prompts
from speculative_encoding.encode import cache_from_prefix

from common import gpu_idle_for_us, write_json
from research.runtime import Transfer, prefill, tensor_from_cache


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--run', default='group-kl-pilot')
    args = parser.parse_args()
    gpu_idle_for_us()
    runner = Transfer(args.direction)
    root = Path('results/research-v2') / args.run / args.direction
    runner.adapter(root / 'best.safetensors')
    manifest = [json.loads(line) for line in Path('.cache/research-v2/full-manifest.jsonl').open()]
    results = []
    for task in ('boolq', 'hotpot', 'quality', 'qasper'):
        row = max((r for r in manifest if r['task'] == task), key=lambda r: r['lengths'][runner.target_name])
        ids = runner.th + runner.tt.encode(row['doc'], add_special_tokens=False)
        native = prefill(runner.dst, ids)
        imported = cache_from_prefix(runner.dst, tensor_from_cache(native))
        q = prompts.render_question(runner.tt, row['question'], model=runner.target_name, metric='free',
                                    max_tokens=32, sampling={'temperature': 0.0})
        seq = torch.tensor(q.after_ids, device=runner.dst.device)
        positions = torch.arange(len(ids), len(ids) + len(seq), device=seq.device)
        expected = runner.dst.logits(runner.dst.forward(seq, positions, native)[-1:]).float()
        actual = runner.dst.logits(runner.dst.forward(seq, positions, imported)[-1:]).float()
        error = float((actual - expected).norm() / expected.norm())
        if error > 1e-5 or actual.argmax().item() != expected.argmax().item():
            raise RuntimeError(f'Native reinsertion failed at {len(ids)} tokens')
        del native, imported, expected, actual
        answer = runner.generate(row, max_tokens=32)
        result = dict(task=task, case=row['case'], target_tokens=len(ids), relative_logit_error=error,
                      mapped_generation=answer['text'], peak_bytes=torch.cuda.max_memory_allocated())
        results.append(result)
        write_json(root / 'long-control.json', results)
        print('LONG CONTROL', task, len(ids), error, repr(answer['text'][:80]), flush=True)


if __name__ == '__main__':
    main()
