"""Private follow-up on exact binding with a fixed joint adapter as initialization."""

import argparse
import json
from pathlib import Path
import random
import shutil
import sys
from unittest.mock import patch
from uuid import UUID

from speculative_encoding import prompts

from common import write_json
from research import train, copy_curriculum
from research.checkpoint_archive import digest

RUN = 'binding-192'
ROOT = Path('results/research-v2')
STEPS = 192


def registry(tokenizer, index, development=False):
    # The seed namespace and wording do not come from an evaluation manifest.
    rng = random.Random(f'crosswalk-binding/v1/{development}/{index}')
    length = (1024, 3072, 5120, 8192)[index % 4]
    layout = (index // 4) % 2
    formats = ['Source {0} has destination {1}.', '{0} | {1}']
    header = ('Routing records\n' if layout == 0 else 'Source ID | Destination ID\n')
    pairs = []
    used = set()

    def uid():
        value = str(UUID(int=rng.getrandbits(128), version=4))
        while value in used:
            value = str(UUID(int=rng.getrandbits(128), version=4))
        used.add(value)
        return value

    while True:
        pairs.extend((uid(), uid()) for _ in range(8))
        doc = header + '\n'.join(formats[layout].format(*p) for p in pairs)
        if len(tokenizer.encode(doc, add_special_tokens=False)) >= length:
            break
    # Sample uniformly within alternating thirds and vary format independently.
    third = (index % 4 + index // 8) % 3
    start = third * len(pairs) // 3
    stop = (third + 1) * len(pairs) // 3
    key, value = pairs[rng.randrange(start, stop)]
    question = rng.choice([
        f'Give the destination ID corresponding to source {key}. Return only the ID.',
        f'Where does {key} route? Copy the complete destination identifier.',
        f'Find source ID {key} and report its destination.',
    ])
    return doc, question, value


def binding_example(runner, step, seed_offset=0):
    text, query, value = registry(runner.tt, step // 2, development=bool(seed_offset))
    prompt = prompts.render_question(runner.tt, query, model=runner.target_name,
                                     metric='free', max_tokens=128, sampling={'temperature': 0.0})
    ids = list(prompt.after_ids) + runner.tt.encode(value, add_special_tokens=False)
    return text, ids + [runner.tt.eos_token_id], len(prompt.after_ids) - 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    args = parser.parse_args()
    base = ROOT / 'joint-copy-768' / args.direction
    folder = ROOT / RUN / args.direction
    folder.mkdir(parents=True, exist_ok=True)
    if json.loads((base / 'complete.json').read_text())['steps'] != 768:
        raise ValueError('Parent fit incomplete')
    source = base / 'best.safetensors'
    command = ['train', '--run', RUN, '--direction', args.direction, '--steps', str(STEPS),
               '--joint-kv', '--copy-every', '2', '--dev-copy-every', '2', '--dev-cases', '32',
               '--rank', '16', '--accumulate', '4', '--learning-rate', '0.000007']
    spec = dict(arguments=command, source=str(source), parent_sha256=digest(source),
                module_sha256=digest(Path(__file__)), trainer_sha256=digest(Path(train.__file__)),
                initialization='The file named ridge.safetensors in this run is a copy of the selected parent.',
                objective='Receiver KL on two generated ID bindings, one natural QA and one natural continuation per update. The binding loss starts immediately before the answer. Development uses independent seeds and natural articles.',
                scope='Exploratory fit motivated by private retrieval errors. Excluded from the primary public comparison.')
    spec_path = folder / 'binding-spec.json'
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError('Binding fit changed')
    write_json(spec_path, spec)
    initial = folder / 'ridge.safetensors'
    if not initial.exists():
        temp = initial.with_suffix('.tmp')
        shutil.copyfile(source, temp)
        temp.replace(initial)
    if digest(initial) != spec['parent_sha256']:
        raise ValueError('Parent checkpoint differs')
    natural = train.example

    def natural_train(runner, rows, index):
        return natural(runner, rows, 3072 + index // 2)

    def dev(runner, rows, index, copy_every):
        if index % 2:
            return binding_example(runner, index, seed_offset=1)
        return natural(runner, rows, index // 2)

    # Keep the already-running trainer unchanged. The substitutions are scoped
    # to this process, recorded above, and removed even if the fit is interrupted.
    with (patch.object(sys, 'argv', command), patch.object(train, 'example', natural_train),
          patch.object(train, 'development_example', dev),
          patch.object(copy_curriculum, 'example', binding_example)):
        train.main()


if __name__ == '__main__':
    main()
