"""Retain selected checkpoints while the trainer atomically replaces its best file."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from safetensors import SafetensorError, safe_open


def digest(path):
    result = sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def capture(root):
    source = root / 'best.safetensors'
    if not source.exists():
        return None
    try:
        with safe_open(source, framework='pt', device='cpu') as file:
            step = int(file.metadata().get('training_steps', 0))
    except SafetensorError:
        # The initial ridge-to-best copy can still be in progress. Later fitted
        # checkpoints are installed by atomic replacement.
        if (root / 'complete.json').exists():
            raise
        return None
    if step <= 0:
        return None
    archive = root / 'selected-checkpoints'
    archive.mkdir(exist_ok=True)
    if (archive / f'{step:04}.json').exists():
        return None
    pending = archive / f'.pin-{os.getpid()}.safetensors'
    # save_packet writes a temporary file and replaces the pathname. Linking
    # pins that immutable inode even if the next update replaces best again.
    os.link(source, pending)
    try:
        with safe_open(pending, framework='pt', device='cpu') as file:
            metadata = file.metadata()
        step = int(metadata.get('training_steps', 0))
        if step <= 0:
            raise ValueError('Expected a fitted selected checkpoint')
        destination = archive / f'{step:04}.safetensors'
        if destination.exists():
            pending.unlink()
            with safe_open(destination, framework='pt', device='cpu') as file:
                metadata = file.metadata()
            if int(metadata['training_steps']) != step:
                raise ValueError('Archive filename and checkpoint step disagree')
        else:
            pending.rename(destination)
        record = dict(step=step, checkpoint=str(destination), sha256=digest(destination),
                      metadata=metadata, source=str(source),
                      note='Selected checkpoints retained by hard link before future atomic replacements; not all optimizer steps are saved.')
        path = archive / f'{step:04}.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2) + '\n')
        temporary.replace(path)
        return record
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--directions', nargs='+', choices=('forward', 'reverse'), default=['forward', 'reverse'])
    args = parser.parse_args()
    if any(Path(name).name != name for name in args.runs):
        parser.error('Run names must be single directory names')
    roots = [Path('results/research-v2') / run / direction for run in args.runs for direction in args.directions]
    while True:
        for root in roots:
            record = capture(root)
            if record:
                print('ARCHIVED', record['checkpoint'], record['sha256'], flush=True)
        if all((root / 'complete.json').exists() for root in roots):
            return
        time.sleep(15)


if __name__ == '__main__':
    main()
