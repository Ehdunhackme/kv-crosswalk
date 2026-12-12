"""Measure the cost and quality of the first-token and 128-token tail intervention."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from hashlib import sha256

import torch
from speculative_encoding.encode import cache_from_prefix

from common import gpu_idle_for_us, write_json
from research.checkpoint_archive import digest
from research.inference import decode, native_protocol
from research.metrics import score_result
from research.report import interval
from research.runtime import tensor_from_cache
from research.segment_runtime import SegmentTransfer
from research.timing import measure


def repair_counts(document_tokens, tail):
    if document_tokens < 1 or tail < 0:
        raise ValueError('Expected a nonempty document and nonnegative tail')
    return 1, min(tail, document_tokens - 1)


class Repaired(SegmentTransfer):
    repair = False

    def mapped(self, text):
        if not self.repair:
            return super().mapped(text)
        ids = self.tt.encode(text, add_special_tokens=False)
        sink, count = repair_counts(len(ids), 128)
        prefix = super().mapped(text, sink=sink)
        if not count:
            return prefix
        start = prefix.shape[2] - count
        cache = cache_from_prefix(self.dst, prefix[:, :, :start])
        tokens = torch.tensor(ids[-count:], device=self.dst.device)
        self.dst.forward(tokens, torch.arange(start, start + count, device=tokens.device), cache)
        result = tensor_from_cache(cache)
        if result.shape != prefix.shape:
            raise ValueError('Tail repair changed cache geometry')
        return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward','reverse'), required=True)
    parser.add_argument('--run', default='described-reference-01')
    parser.add_argument('--backend', choices=('segments','cumsum'), default='segments')
    args = parser.parse_args()
    root = Path('results/research-v2') / args.run / args.direction
    adapter = root / 'portable.safetensors'
    out = root / ('sink1-tail128-' + args.backend)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision('high')
    tasks = defaultdict(list)
    tracked = [Path('research') / (n + '.py') for n in ('repair_reference','runtime','token_features',
               'execution','fast_runtime','segment_runtime','inference','timing','metrics','report')]
    inputs = {}
    for name in ('natural-development.jsonl','synthetic-dev-chat512/manifest.jsonl'):
        manifest = Path('.cache/research-v2') / name
        inputs[str(manifest)] = digest(manifest)
        for line in manifest.open():
            row = json.loads(line)
            tasks[row['task']].append(row)
    if sum(map(len,tasks.values())) != 536 or len(tasks) != 16:
        raise ValueError('Incomplete private manifests')
    config = dict(arguments=vars(args), native_protocol=native_protocol(), adapter_sha256=digest(adapter),
                  inputs=inputs, code_sha256={str(p):digest(p) for p in tracked},
                  source_chunk=0, sink=1, tail=128,
                  boundary='First document token computed natively. Last 128 nonoverlapping tokens recomputed by receiver against the earlier prefix. Full path includes source and repair costs. Receiver requires document tokens. Short documents can be entirely native. No serving overlap or network.')
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text()) != config:
        raise ValueError('Reference repair control changed')
    write_json(out/'config.json',config)
    gpu_idle_for_us()
    runner = Repaired(args.direction)
    runner.segment_enabled = args.backend == 'segments'
    runner.source_chunk = 0
    runner.adapter(adapter)
    summary = {}
    for task, rows in tasks.items():
        block = []
        for row in rows:
            gpu_idle_for_us()
            path = out / task / (sha256(row['case'].encode()).hexdigest() + '.json')
            n = row['lengths'][runner.target_name]
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                runner.repair = True
                prefix = runner.mapped(row['doc'])
                answer = decode(runner.dst,runner.tt,runner.target_name,prefix,row['question'],row['max_tokens'])
                del prefix
                write_json(path,dict(case=row['case'],docid=row['docid'],task=task,text=answer['text'],
                    finish_reason=answer.get('finish_reason'),score=score_result(row,answer['text']),
                    document_tokens=n, native_tokens=sum(repair_counts(n,128))))
            record = json.loads(path.read_text())
            if (record['case'] != row['case'] or record['docid'] != row['docid'] or record['task'] != task
                    or record['document_tokens'] != n or record['native_tokens'] != sum(repair_counts(n,128))
                    or record['score'] != score_result(row,record['text'])):
                raise ValueError(f'Invalid repair record {path}')
            block.append(dict(record,docid=row.get('article',row['docid'])))
        summary[task] = dict(score=interval(block),
            fully_native_score=interval([r for r in block if r['native_tokens'] == r['document_tokens']]),
            partial_score=interval([r for r in block if r['native_tokens'] < r['document_tokens']]),
            fully_recomputed=sum(
            r['native_tokens'] == r['document_tokens'] for r in block),
            recomputed_token_fraction=sum(r['native_tokens'] for r in block)/sum(r['document_tokens'] for r in block),
            length_terminated=sum(r['finish_reason']=='length' for r in block))
        print('REPAIR',task,summary[task],flush=True)
    write_json(out/'quality.json',summary)
    trials = []
    for task in ('squad-development','quality','ruler_niah_single_3_4096','ruler_niah_single_3_16384'):
        for i,row in enumerate(tasks[task][:10]):
            gpu_idle_for_us()
            order = [False,True]
            random.Random(20261212+i).shuffle(order)
            paired = dict(task=task, case=row['case'], docid=row['docid'],lengths=row['lengths'])
            for enabled in order:
                runner.repair = enabled
                paired['repair' if enabled else 'plain'] = measure(runner,row,['transfer'])['transfer']
            if i>=2:
                trials.append(paired)
    if len(trials) != 32:
        raise ValueError('Expected eight paired timings on each of four workloads')
    write_json(out/'trials.json',trials)
    write_json(out/'complete.json',dict(quality_cases=sum(map(len,tasks.values())),paired_trials=len(trials),
        complete=True,config_sha256=digest(out/'config.json'),quality_sha256=digest(out/'quality.json'),
        trials_sha256=digest(out/'trials.json')))


if __name__ == '__main__':
    main()
