"""Keep a candidate's fit and immediate validation together in one GPU lease."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--mode', choices=('group', 'joint', 'identity'), required=True)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--support', type=int, default=3)
    parser.add_argument('--reuse-native')
    parser.add_argument('--manifest', default='.cache/research-v2/synthetic-dev/manifest.jsonl')
    parser.add_argument('--full-development', action='store_true')
    args = parser.parse_args()
    root = Path('results/research-v2') / args.run / args.direction
    root.mkdir(parents=True, exist_ok=True)
    train = ['train', '--direction', args.direction, '--run', args.run, '--steps', str(args.steps),
             '--calibration', '128', '--support', str(args.support), '--learning-rate', '0.00001', '--accumulate', '4',
             '--copy-every', '4', '--dev-copy-every', '4', '--calibration-copy-every', '4']
    if args.mode == 'joint':
        train.append('--joint-kv')
    elif args.mode == 'identity':
        train += ['--alignment', 'overlap', '--token-identity']
    evaluate = ['evaluate', '--direction', args.direction, '--adapter', str(root / 'portable.safetensors'),
                '--manifest', args.manifest, '--arms', 'transfer', 'target', 'source',
                '--out', str(root / 'copy-development'), '--matmul-precision', 'high', '--source-chunk', '0']
    if not args.full_development:
        evaluate += ['--tasks', 'ruler_niah_single_3_4096', 'ruler_niah_multikey_3_4096']
    if args.reuse_native:
        evaluate += ['--reuse-native', args.reuse_native]
    commands = [train,
                ['portable', 'export', '--direction', args.direction, '--adapter', str(root / 'best.safetensors'),
                 '--out', str(root / 'portable.safetensors')], evaluate,
                ['development', '--direction', args.direction, '--run', args.run]]
    tracked = [Path('research') / (name + '.py') for name in ('copy_study', 'train', 'copy_curriculum',
               'runtime', 'execution', 'fast_runtime', 'token_features', 'portable', 'evaluate', 'development')]

    def hashes():
        return {str(path): sha256(path.read_bytes()).hexdigest() for path in tracked}

    record = dict(arguments=vars(args), commands=commands, code_sha256=hashes())
    configuration = root / 'sequence.json'
    if configuration.exists() and json.loads(configuration.read_text()) != record:
        raise ValueError('Candidate sequence changed')
    configuration.write_text(json.dumps(record, indent=2) + '\n')
    for command in commands:
        if hashes() != record['code_sha256']:
            raise ValueError('Code changed between candidate stages')
        print('STAGE', command[0], args.run, args.direction, flush=True)
        subprocess.run([sys.executable, '-u', '-m', 'research.' + command[0], *command[1:]], check=True)


if __name__ == '__main__':
    main()
