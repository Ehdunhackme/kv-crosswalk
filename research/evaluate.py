import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from speculative_encoding import prompts
from speculative_encoding.serving.hf_engine import answer_batch

from common import gpu_idle_for_us, write_json
from research.metrics import score_result
from research.fast_runtime import FastTransfer
from research.runtime import prefill, tensor_from_cache


class Evaluator(FastTransfer):
    def answer(self, row, arm, limit):
        key = (arm, row['docid'])
        if getattr(self, '_prefix_key', None) != key:
            self._prefix = None
            if arm == 'transfer':
                prefix = self.mapped(row['doc'])
            else:
                model, tok, header = (self.src, self.st, self.sh) if arm == 'source' else (self.dst, self.tt, self.th)
                ids = header + ([] if arm == 'empty' else tok.encode(row['doc'], add_special_tokens=False))
                prefix = tensor_from_cache(prefill(model, ids))
            self._prefix = prefix
            self._prefix_key = key
        model, tok, name = (self.src, self.st, self.source_name) if arm == 'source' else (self.dst, self.tt, self.target_name)
        question = prompts.render_question(tok, row['question'], model=name, metric='free',
                                           max_tokens=limit, sampling={'temperature': 0.0})
        return answer_batch(model, tok, self._prefix, None, [question], top_logprobs=0)[0]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--manifest', type=Path, default=Path('.cache/research-v2/full-manifest.jsonl'))
    parser.add_argument('--arms', nargs='+', default=['transfer', 'target', 'source', 'empty'])
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--reuse-native', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    manifest_path = args.manifest
    rows = [json.loads(line) for line in manifest_path.open()]
    args.tasks = args.tasks or list(dict.fromkeys(r['task'] for r in rows))
    config = dict(direction=args.direction, adapter=str(args.adapter),
                  adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
                  manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
                  tasks=args.tasks, arms=args.arms, max_tokens=args.max_tokens, limit=args.limit,
                  reuse_native=str(args.reuse_native) if args.reuse_native else None,
                  code_sha256={str(p): sha256(p.read_bytes()).hexdigest() for p in
                               (Path(__file__), Path('research/runtime.py'), Path('research/fast_runtime.py'), Path('bench/scoring.py'), Path('research/metrics.py'))})
    config_path = args.out / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Cannot resume with a changed checkpoint, manifest or generation configuration')
    write_json(config_path, config)
    rows = [r for r in rows if r['task'] in args.tasks]
    rows.sort(key=lambda r: (args.tasks.index(r['task']), r['docid'], r['case']))
    if args.limit:
        rows = rows[:args.limit]
    gpu_idle_for_us()
    reusable = None
    if args.reuse_native:
        reusable = json.loads((args.reuse_native / 'config.json').read_text())
        if reusable['direction'] == args.direction or any(reusable[k] != config[k] for k in
                ('manifest_sha256', 'max_tokens', 'code_sha256')):
            raise ValueError('Native reuse requires opposite direction and identical data, generation and code')
    runner = Evaluator(args.direction)
    runner.adapter(args.adapter)
    counts = Counter()
    for arm in args.arms:
        for row in rows:
            folder = args.out / row['task'] / arm
            folder.mkdir(exist_ok=True, parents=True)
            path = folder / (sha256(row['case'].encode()).hexdigest() + '.json')
            if path.exists():
                result = json.loads(path.read_text())
                if result['case'] != row['case']:
                    raise ValueError('Case identity mismatch')
                if result['status'] == 'ok':
                    counts[f"{row['task']}/{arm}/ok"] += 1
                    continue
            gpu_idle_for_us()
            started = time.perf_counter()
            try:
                reused_path = args.reuse_native / row['task'] / ('target' if arm == 'source' else 'source') / path.name if reusable and arm in ('source', 'target') else None
                if reused_path:
                    result = json.loads(reused_path.read_text())
                    if result['status'] != 'ok' or result['case'] != row['case'] or result['docid'] != row['docid']:
                        raise ValueError('Invalid native reuse record')
                    result = dict(result, arm=arm, reused_from=str(reused_path),
                                  reused_sha256=sha256(reused_path.read_bytes()).hexdigest())
                else:
                    answer = runner.answer(row, arm, row.get('max_tokens', args.max_tokens))
                    result = dict(case=row['case'], docid=row['docid'], task=row['task'], arm=arm,
                                  lengths=row['lengths'], status='ok', text=answer['text'],
                                  finish_reason=answer.get('finish_reason'),
                                  score=score_result(row, answer['text']),
                                  seconds=time.perf_counter() - started)
            except (torch.OutOfMemoryError, ValueError) as error:
                torch.cuda.empty_cache()
                result = dict(case=row['case'], docid=row['docid'], task=row['task'], arm=arm,
                              lengths=row['lengths'], status='error', error=str(error))
            write_json(path, result)
            counts[f"{row['task']}/{arm}/{result['status']}"] += 1
            if sum(counts.values()) % 40 == 0:
                write_json(args.out / 'progress.json', dict(counts=dict(counts), expected=len(rows) * len(args.arms)))
                print('EVALUATED', sum(counts.values()), '/', len(rows) * len(args.arms), flush=True)
    expected = len(rows) * len(args.arms)
    complete = sum(value for key, value in counts.items() if key.endswith('/ok')) == expected
    write_json(args.out / 'completion.json', dict(complete=complete, expected=expected, counts=dict(counts)))
    print('COMPLETE' if complete else 'INCOMPLETE', json.dumps(dict(counts)), flush=True)
    if not complete:
        raise RuntimeError('Unresolved evaluation cases remain')


if __name__ == '__main__':
    main()
