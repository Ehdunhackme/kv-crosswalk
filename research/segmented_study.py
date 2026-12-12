"""Validate direct pooling after each candidate's original private checks finish."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time


def completed(folder):
    path = folder / 'completion.json'
    return path.exists() and json.loads(path.read_text()).get('complete') is True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--copy-reference', default='copy-development')
    args = parser.parse_args()
    if Path(args.run).name != args.run or Path(args.copy_reference).name != args.copy_reference:
        parser.error('Run and evaluation names must be single directory names')
    root = Path('results/research-v2') / args.run / args.direction
    natural = root / 'natural-development'
    synthetic = root / args.copy_reference
    deadline = time.monotonic() + 24 * 3600
    while not ((root / 'complete.json').exists() and (root / 'portable.safetensors').exists()
               and completed(natural) and completed(synthetic)):
        if time.monotonic() > deadline:
            raise TimeoutError('Original private checks did not finish within 24 hours')
        time.sleep(30)
    adapter = root / 'portable.safetensors'
    base = [sys.executable, '-u', '-m', 'research.worker', '--slice-seconds', '600', '--backend', 'segments',
            '--direction', args.direction, '--adapter', str(adapter), '--source-chunk', '0',
            '--matmul-precision', 'high']
    commands = [
        ['bin/research-v2', 'handoff_control', '--backend', 'segments', '--adapter', str(adapter),
         '--out', str(root / 'segmented-handoff-control')],
        ['bin/research-v2', 'segment_control', '--direction', args.direction, '--adapter', str(adapter),
         '--out', str(root / 'segment-control')],
        base + ['--manifest', '.cache/research-v2/synthetic-dev-chat512/manifest.jsonl',
                '--arms', 'transfer', 'target', 'source', '--reuse-native', str(synthetic),
                '--out', str(root / 'segmented-copy-development')],
        base + ['--manifest', '.cache/research-v2/natural-development.jsonl', '--reuse-native', str(natural),
                '--out', str(root / 'segmented-natural-development')],
        ['bin/research-v2', 'segmented_timing', '--direction', args.direction, '--adapter', str(adapter),
         '--out', str(root / 'segmented-timing'), '--source-chunk', '0', '--matmul-precision', 'high'],
    ]
    tracked = [Path('research') / (name + '.py') for name in
               ('segmented_study', 'segmented', 'segment_control', 'segment_runtime', 'worker',
                'handoff_control', 'evaluate', 'timing', 'runtime', 'execution', 'fast_runtime',
                'token_features', 'portable', 'inference')]
    hashes = {str(p): sha256(p.read_bytes()).hexdigest() for p in tracked}
    checkpoint = sha256(adapter.read_bytes()).hexdigest()
    record = dict(arguments=vars(args), commands=commands, code_sha256=hashes, adapter_sha256=checkpoint)
    plan = root / 'segmented-study.json'
    if plan.exists() and json.loads(plan.read_text()) != record:
        raise ValueError('Segmented study protocol changed')
    plan.write_text(json.dumps(record, indent=2) + '\n')
    for command in commands:
        if sha256(adapter.read_bytes()).hexdigest() != checkpoint:
            raise ValueError('Checkpoint changed during the segmented study')
        if any(sha256(Path(p).read_bytes()).hexdigest() != v for p, v in hashes.items()):
            raise ValueError('Code changed between segmented study stages')
        print('SEGMENTED STUDY', command, flush=True)
        subprocess.run(command, check=True)
    plan.with_name('segmented-study-complete.json').write_text(json.dumps(dict(
        complete=True, plan_sha256=sha256(plan.read_bytes()).hexdigest())) + '\n')


if __name__ == '__main__':
    main()
