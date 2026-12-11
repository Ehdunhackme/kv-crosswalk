"""Run the broader private check after a fitted candidate and controls finish."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time


def complete(path):
    return path.exists() and json.loads(path.read_text()).get('complete') is True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    root = Path('results/research-v2') / args.run / args.direction
    baseline = Path('results/research-v2/prenorm-kl-01/forward/natural-development')
    # Waiting never acquires the GPU lock. Each child acquires its own lease.
    deadline = time.monotonic() + 24 * 3600
    while not (complete(root / 'copy-development/completion.json')
               and complete(baseline / 'completion.json')
               and (root / 'complete.json').exists()
               and (root / 'portable.safetensors').exists()):
        if time.monotonic() > deadline:
            raise TimeoutError('Prerequisites did not finish within 24 hours; inspect their logs')
        time.sleep(30)
    adapter = root / 'portable.safetensors'
    manifest = Path('.cache/research-v2/natural-development.jsonl')
    commands = [
        ['bin/research-v2', 'handoff_control', '--adapter', str(adapter), '--out', str(root / 'handoff-control')],
        [sys.executable, '-u', '-m', 'research.worker', '--slice-seconds', '600',
         '--direction', args.direction, '--adapter', str(adapter), '--manifest', str(manifest),
         '--out', str(root / 'natural-development'), '--reuse-native', str(baseline),
         '--source-chunk', '0', '--matmul-precision', 'high'],
        ['bin/research-v2', 'timing', '--direction', args.direction, '--adapter', str(adapter),
         '--out', str(root / 'timing'), '--source-chunk', '0', '--matmul-precision', 'high'],
    ]
    tracked = [Path('research') / (name + '.py') for name in
               ('study_followup', 'evaluate', 'handoff_control', 'portable', 'runtime',
                'execution', 'fast_runtime', 'token_features', 'timing', 'inference')]
    hashes = {str(p): sha256(p.read_bytes()).hexdigest() for p in tracked}
    record = dict(commands=commands, code_sha256=hashes,
                  adapter_sha256=sha256(adapter.read_bytes()).hexdigest(),
                  manifest_sha256=sha256(manifest.read_bytes()).hexdigest())
    plan = root / 'followup.json'
    if plan.exists() and json.loads(plan.read_text()) != record:
        raise ValueError('Follow-up protocol changed')
    plan.write_text(json.dumps(record, indent=2) + '\n')
    for command in commands:
        if any(sha256(Path(name).read_bytes()).hexdigest() != value for name, value in hashes.items()):
            raise ValueError('Code changed between follow-up stages')
        print('FOLLOWUP', command, flush=True)
        subprocess.run(command, check=True)
    (root / 'followup-complete.json').write_text(json.dumps(dict(
        plan_sha256=sha256(plan.read_bytes()).hexdigest())) + '\n')


if __name__ == '__main__':
    main()
