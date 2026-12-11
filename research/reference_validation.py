"""Evaluate fixed private manifests once the reference fits and controls exist."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    root = Path('results/research-v2')
    natural = root / 'prenorm-kl-01/forward/natural-development'
    synthetic = root / 'joint-copy-768/forward/copy-development'
    deadline = time.monotonic() + 24 * 3600
    while True:
        fits = all((root / 'described-reference-01' / d / name).exists()
                   for d in ('forward', 'reverse')
                   for name in ('reference-complete.json', 'portable.safetensors'))
        controls = all((p / 'completion.json').exists()
                       and json.loads((p / 'completion.json').read_text()).get('complete') is True
                       for p in (natural, synthetic))
        if fits and controls:
            break
        if time.monotonic() > deadline:
            raise TimeoutError('Reference prerequisites did not finish within 24 hours')
        time.sleep(30)
    commands = []
    for direction in ('forward', 'reverse'):
        for run in ('prenorm-kl-01', 'described-reference-01'):
            folder = root / run / direction
            adapter = folder / 'portable.safetensors'
            base = [sys.executable, '-u', '-m', 'research.worker', '--slice-seconds', '600',
                    '--direction', direction, '--adapter', str(adapter), '--source-chunk', '0',
                    '--matmul-precision', 'high']
            commands.append(base + ['--manifest', '.cache/research-v2/synthetic-dev-chat512/manifest.jsonl',
                '--arms', 'transfer', 'target', 'source', '--out', str(folder / 'copy-development-512'),
                '--reuse-native', str(synthetic)])
            if run == 'described-reference-01':
                commands.append(base + ['--manifest', '.cache/research-v2/natural-development.jsonl',
                    '--out', str(folder / 'natural-development'), '--reuse-native', str(natural)])
    tracked = [Path('research') / (name + '.py') for name in
               ('reference_validation', 'evaluate', 'runtime', 'execution', 'fast_runtime', 'token_features', 'inference')]
    hashes = {str(p): sha256(p.read_bytes()).hexdigest() for p in tracked}
    checkpoints = {str(root / run / d / 'portable.safetensors'):
                   sha256((root / run / d / 'portable.safetensors').read_bytes()).hexdigest()
                   for run in ('prenorm-kl-01', 'described-reference-01') for d in ('forward', 'reverse')}
    plan = root / 'described-reference-01/validation-plan.json'
    record = dict(commands=commands, code_sha256=hashes, adapter_sha256=checkpoints)
    if plan.exists() and json.loads(plan.read_text()) != record:
        raise ValueError('Reference validation configuration changed')
    plan.write_text(json.dumps(record, indent=2) + '\n')
    for command in commands:
        if any(sha256(Path(p).read_bytes()).hexdigest() != v for p, v in {**hashes, **checkpoints}.items()):
            raise ValueError('Reference validation source or checkpoint changed')
        print('REFERENCE VALIDATION', command, flush=True)
        subprocess.run(command, check=True)
    plan.with_name('validation-complete.json').write_text(json.dumps(dict(
        complete=True, plan_sha256=sha256(plan.read_bytes()).hexdigest())) + '\n')


if __name__ == '__main__':
    main()
