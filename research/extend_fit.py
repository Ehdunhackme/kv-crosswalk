"""Continue a completed fit in a new folder with unchanged data and optimizer."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--steps', type=int, required=True)
    args = parser.parse_args()
    configuration = json.loads((args.source / 'config.json').read_text())
    complete = json.loads((args.source / 'complete.json').read_text())
    state = torch.load(args.source / 'resume.pt', map_location='cpu', weights_only=True)
    if complete['steps'] != state['step'] or complete['steps'] != configuration['steps']:
        raise ValueError('Source fit is not consistently complete')
    if args.steps <= state['step']:
        raise ValueError('Extension must add optimizer updates')
    for name, expected in configuration['sha256'].items():
        if sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Source data or training code changed: {name}')
    destination = Path('results/research-v2') / args.run / configuration['direction']
    if destination.exists():
        raise ValueError('Extension destination already exists')
    paths = [args.source / name for name in ('ridge.safetensors', 'best.safetensors', 'resume.pt', 'training.jsonl')]
    paths += sorted(args.source.glob('dev-*.json'))
    hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in paths}
    destination.mkdir(parents=True)
    for path in paths:
        shutil.copy2(path, destination / path.name)
        if sha256((destination / path.name).read_bytes()).hexdigest() != hashes[str(path)]:
            raise ValueError('Copied checkpoint hash mismatch')
    updated = dict(configuration, run=args.run, steps=args.steps)
    (destination / 'config.json').write_text(json.dumps(updated, indent=2) + '\n')
    (destination / 'extension.json').write_text(json.dumps(dict(source=str(args.source),
        source_config=configuration, inherited_steps=state['step'], additional_steps=args.steps-state['step'],
        source_sha256=hashes, note='Optimizer, best checkpoint and training history retained; evaluation outputs are not copied.'), indent=2) + '\n')
    print(json.dumps(dict(destination=str(destination), inherited_steps=state['step'], target_steps=args.steps)))


if __name__ == '__main__':
    main()
