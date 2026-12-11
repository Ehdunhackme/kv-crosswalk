import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from bench.scoring import score
from common import gpu_idle_for_us, write_json
from research.execution import ExecutionTransfer
from research.train import balanced, example, prepare, loss_for


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--run', default='group-kl-pilot')
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    folder = Path('results/research-v2') / args.run / args.direction
    out = folder / 'development'
    out.mkdir(exist_ok=True)
    dev = balanced([json.loads(line) for line in Path('.cache/research-v2/dev.jsonl').open()])[:32]
    runner = ExecutionTransfer(args.direction)
    results = defaultdict(list)
    for name in ('ridge', 'best'):
        runner.adapter(folder / (name + '.safetensors'))
        w = runner.weights['w']
        a = w.new_zeros(w.shape[0], w.shape[1], 1)
        b = w.new_zeros(w.shape[0], 1, w.shape[2])
        losses = []
        for index in range(12):
            gpu_idle_for_us()
            text, seq, begin = example(runner, dev, index)
            prepared = prepare(runner, text, seq, begin)
            losses.append(float(loss_for(runner, prepared, a, b, begin)))
            del prepared
        write_json(out / (name + '-kl.json'), dict(mean=sum(losses) / len(losses), cases=losses))
        for index, row in enumerate(dev):
            arms = ['transfer', 'target', 'source'] if name == 'ridge' else ['transfer']
            for arm in arms:
                path = out / f'{name}-{arm}-{index:03}.json'
                if path.exists():
                    record = json.loads(path.read_text())
                else:
                    gpu_idle_for_us()
                    answer = runner.generate(row, arm=arm, max_tokens=128)
                    task = 'quality' if row['origin'] == 'quality-train' else 'hotpot'
                    record = dict(article=row['article'], docid=row['docid'], origin=row['origin'],
                                  text=answer['text'], answer=row['answer'],
                                  score=score(task, answer['text'], [row['answer']]))
                    write_json(path, record)
                results[f'{name}/{arm}/{row["origin"]}'].append(record['score'])
        print(name, 'KL', sum(losses) / len(losses), flush=True)
    summary = {key: dict(n=len(values), score=sum(values) / len(values)) for key, values in results.items()}
    write_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
