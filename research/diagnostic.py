import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from bench.scoring import score
from common import gpu_idle_for_us, write_json
from direct.handoff import map_packet
from research.runtime import Transfer

CHECKPOINTS = {
    'forward': [('ridge', 'results/demo-forward/learned.safetensors'),
                ('coverage', 'results/coverage-forward/expanded.safetensors'),
                ('precision', 'results/contrast-forward/near-miss.safetensors')],
    'reverse': [('ridge', 'results/demo-reverse/learned.safetensors'),
                ('precision', 'results/precision-reverse/lexical-tuned.safetensors')],
}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=CHECKPOINTS, required=True)
    args = parser.parse_args()
    out = Path('results/research-v2/diagnostic') / args.direction
    out.mkdir(parents=True, exist_ok=True)
    gpu_idle_for_us()
    runner = Transfer(args.direction)
    selected = []
    manifest = [json.loads(line) for line in Path('.cache/public-bench/manifest.jsonl').open()]
    for task in ('boolq', 'hotpot', 'quality', 'qasper'):
        cohort = sorted([r for r in manifest if r['task'] == task], key=lambda r: sha256(r['case'].encode()).hexdigest())
        selected.extend(cohort[:4])
    # These already-published examples diagnose mechanisms. Selection of trained
    # checkpoints will use the independent training-development split.
    write_json(out / 'protocol.json', dict(direction=args.direction, cases=[r['case'] for r in selected],
               use='mechanism diagnostics on previously evaluated items', checkpoints=CHECKPOINTS[args.direction]))
    for label, checkpoint in CHECKPOINTS[args.direction]:
        runner.adapter(Path(checkpoint))
        if label == 'precision' and args.direction == 'forward':
            row = selected[0]
            old = map_packet(runner.meta, runner.weights, runner.src, runner.st, runner.tt, row['doc'])
            new = runner.mapped(row['doc'])
            relative = float((old.float() - new.float()).norm() / old.float().norm())
            write_json(out / 'runtime-control.json', dict(relative_cache_error=relative,
                       old_shape=list(old.shape), new_shape=list(new.shape)))
            if relative > 0.03:
                raise RuntimeError(f'New runtime differs from original cache by {relative}')
            del old, new
        for row in selected:
            variants = [('mapped', {})]
            if label == 'precision':
                variants += [('sink4', {'sink': 4}), ('sink32_tail128', {'sink': 32, 'tail': 128}),
                             ('key085', {'key_scale': 0.85}), ('key115', {'key_scale': 1.15})]
            for variant, options in variants:
                path = out / f"{label}-{variant}-{row['task']}-{row['case']}.json"
                if path.exists():
                    continue
                gpu_idle_for_us()
                start = time.perf_counter()
                result = runner.generate(row, max_tokens=64, **options)
                result = {key: result[key] for key in ('text', 'finish_reason') if key in result}
                record = dict(task=row['task'], case=row['case'], checkpoint=checkpoint, label=label,
                              variant=variant, options=options, result=result,
                              score=score(row['task'], result['text'], row['refs']),
                              seconds=time.perf_counter() - start)
                write_json(path, record)
                print(label, variant, row['task'], round(record['score'], 4), repr(result['text'][:100]), flush=True)
    print('COMPLETE', args.direction, flush=True)


if __name__ == '__main__':
    main()
