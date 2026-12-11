"""A separate seed for synthetic development; no public QA examples are used."""

from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from huggingface_hub import snapshot_download
from speculative_encoding.models import CATALOG, load_tokenizer
import yaml

from common import write_json
from research.runtime import tokenize
from research.ruler_data import ROOT, REVISION


def main():
    os.environ['NLTK_DATA'] = str(Path('.cache/nltk').resolve())
    config = yaml.safe_load((ROOT / 'scripts/synthetic.yaml').read_text())
    names = ['niah_single_3', 'niah_multikey_3', 'niah_multivalue', 'niah_multiquery', 'vt', 'cwe', 'fwe']
    spec = importlib.util.spec_from_file_location('ruler_constants', ROOT / 'scripts/data/synthetic/constants.py')
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    model = CATALOG['qwen3-14b']
    tokenizer_path = snapshot_download(model.hf_id, revision=model.revision, local_files_only=True)
    dest = Path('.cache/research-v2/synthetic-dev')
    dest.mkdir(parents=True, exist_ok=True)
    lengths, samples, seed = [4096, 16384], 16, 20261213
    for length in lengths:
        for name in names:
            settings = config[name]
            definition = constants.TASKS[settings['task']]
            output = dest / str(length) / name / 'validation.jsonl'
            if output.exists() and sum(1 for line in output.open()) == samples:
                continue
            command = [sys.executable, str(ROOT / 'scripts/data/synthetic' / (settings['task'] + '.py')),
                       '--save_dir', str(dest / str(length)), '--save_name', name,
                       '--tokenizer_path', tokenizer_path, '--tokenizer_type', 'hf',
                       '--max_seq_length', str(length), '--tokens_to_generate', str(definition['tokens_to_generate']),
                       '--num_samples', str(samples), '--random_seed', str(seed),
                       '--template', definition['template'] + definition.get('answer_prefix', '')]
            for key, value in settings['args'].items():
                command.extend(['--' + key, str(value)])
            subprocess.run(command, check=True)
    tokenizers = {name: load_tokenizer(name) for name in ('ministral3-8b', 'qwen3-14b')}
    manifest = dest / 'manifest.jsonl'
    with manifest.with_suffix('.tmp').open('w') as out:
        for length in lengths:
            for name in names:
                for line in (dest / str(length) / name / 'validation.jsonl').open():
                    raw = json.loads(line)
                    marker = '\nWhat ' if config[name]['task'] == 'niah' else '\nQuestion:'
                    split = raw['input'].rfind(marker)
                    if split < 0:
                        raise ValueError('Missing question boundary')
                    doc, question = raw['input'][:split], raw['input'][split:].strip()
                    row = dict(task=f'ruler_{name}_{length}', case=str(raw['index']), doc=doc, question=question,
                               docid=sha256(doc.encode()).hexdigest(), refs=raw['outputs'], metric='ruler_all',
                               max_tokens=constants.TASKS[config[name]['task']]['tokens_to_generate'],
                               lengths={key: len(tokenize(tok, doc)[0]) for key, tok in tokenizers.items()})
                    out.write(json.dumps(row) + '\n')
    manifest.with_suffix('.tmp').replace(manifest)
    write_json(dest / 'config.json', dict(revision=REVISION, names=names, seed=seed, lengths=lengths,
               samples=samples, expected=len(names) * len(lengths) * samples,
               manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
               purpose='Development selection only; distinct synthetic seed; excludes QA corpora.'))


if __name__ == '__main__':
    main()
