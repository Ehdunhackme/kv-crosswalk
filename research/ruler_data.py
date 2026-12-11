import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen

import yaml
from huggingface_hub import snapshot_download
from speculative_encoding.models import CATALOG, load_tokenizer

from common import write_json
from research.runtime import tokenize


ROOT = Path('vendor/ruler')
DATA = ROOT / 'scripts/data/synthetic/json'
REVISION = 'db43f92ff634bbce1c33d1fb15858aec4bba509a'


def fetch(url):
    with urlopen(Request(url, headers={'User-Agent': 'KV-Crosswalk research/2.0'}), timeout=40) as response:
        return response.read()


def download():
    import html2text
    from bs4 import BeautifulSoup
    word_path = DATA / 'english_words.json'
    if word_path.read_bytes().startswith(b'version https://git-lfs.github.com/spec/v1'):
        expected = word_path.read_text().split('oid sha256:')[1].splitlines()[0]
        content = fetch(f'https://media.githubusercontent.com/media/NVIDIA/RULER/{REVISION}/scripts/data/synthetic/json/english_words.json')
        if sha256(content).hexdigest() != expected:
            raise ValueError('RULER word-list LFS hash mismatch')
        word_path.write_bytes(content)
    urls = (DATA / 'PaulGrahamEssays_URLs.txt').read_text().splitlines()
    folder = Path('.cache/research-v2/ruler-sources')
    folder.mkdir(parents=True, exist_ok=True)

    def essay(url):
        url = url.replace('http://www.paulgraham.com/', 'https://www.paulgraham.com/')
        path = folder / (sha256(url.encode()).hexdigest() + '.txt')
        try:
            if not path.exists():
                raw = fetch(url).decode('utf-8', errors='replace')
                if '.html' in url:
                    converter = html2text.HTML2Text()
                    converter.ignore_images = converter.ignore_tables = converter.escape_all = True
                    converter.reference_links = converter.mark_code = False
                    raw = converter.handle(str(BeautifulSoup(raw, 'html.parser').find('font')))
                if not raw.strip() or raw.strip() == 'None':
                    raise ValueError('Empty essay')
                path.write_text(raw)
            return dict(url=url, sha256=sha256(path.read_bytes()).hexdigest(), path=str(path))
        except Exception as error:
            return dict(url=url, error=str(error))

    with ThreadPoolExecutor(8) as pool:
        sources = list(pool.map(essay, urls))
    good = [r for r in sources if 'error' not in r]
    write_json(folder / 'sources.json', sources)
    if len(good) != len(urls):
        raise ValueError(f'Essay source coverage incomplete: {len(good)}/{len(urls)}')
    good.sort(key=lambda r: ('.html' in r['url'], r['url'].split('/')[-1]))
    write_json(DATA / 'PaulGrahamEssays.json', dict(text=''.join(Path(r['path']).read_text() for r in good)))
    downloads = {
        'squad.json': 'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json',
        'hotpotqa.json': 'https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json',
    }
    for filename, url in downloads.items():
        if not (DATA / filename).exists():
            (DATA / filename).write_bytes(fetch(url))
    write_json(folder / 'data-hashes.json', {p.name: sha256(p.read_bytes()).hexdigest() for p in DATA.glob('*.json')})


def generate(args):
    import nltk
    patch = Path('research/patches/ruler-qa-minimum.patch').resolve()
    applied = subprocess.run(['git', '-C', str(ROOT), 'apply', '--reverse', '--check', str(patch)], capture_output=True)
    if applied.returncode != 0:
        subprocess.run(['git', '-C', str(ROOT), 'apply', '--check', str(patch)], check=True)
        subprocess.run(['git', '-C', str(ROOT), 'apply', str(patch)], check=True)
    os.environ['NLTK_DATA'] = str(Path('.cache/nltk').resolve())
    nltk.data.path.insert(0, os.environ['NLTK_DATA'])
    for name in ('punkt', 'punkt_tab'):
        nltk.download(name, download_dir=os.environ['NLTK_DATA'], quiet=True, raise_on_error=True)
    config = yaml.safe_load((ROOT / 'scripts/synthetic.yaml').read_text())
    spec = importlib.util.spec_from_file_location('ruler_constants', ROOT / 'scripts/data/synthetic/constants.py')
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)
    model = CATALOG['qwen3-14b']
    tokenizer_path = snapshot_download(model.hf_id, revision=model.revision, local_files_only=True)
    dest = Path('.cache/research-v2/ruler')
    dest.mkdir(parents=True, exist_ok=True)
    plan = dict(revision=REVISION, lengths=args.lengths, samples=args.samples, seed=args.seed,
                tokenizer_revision=model.revision, patch_sha256=sha256(patch.read_bytes()).hexdigest())
    if (dest / 'plan.json').exists() and json.loads((dest / 'plan.json').read_text()) != plan:
        raise ValueError('RULER generation plan changed; use a separate experiment directory')
    write_json(dest / 'plan.json', plan)
    for length in args.lengths:
        for task, settings in config.items():
            definition = constants.TASKS[settings['task']]
            output = dest / str(length) / task / 'validation.jsonl'
            if output.exists() and sum(1 for line in output.open()) == args.samples:
                continue
            command = [sys.executable, str(ROOT / 'scripts/data/synthetic' / (settings['task'] + '.py')),
                       '--save_dir', str(dest / str(length)), '--save_name', task,
                       '--tokenizer_path', tokenizer_path, '--tokenizer_type', 'hf',
                       '--max_seq_length', str(length), '--tokens_to_generate', str(definition['tokens_to_generate']),
                       '--num_samples', str(args.samples), '--random_seed', str(args.seed),
                       '--template', definition['template'] + definition.get('answer_prefix', '')]
            for key, value in settings['args'].items():
                command.extend(['--' + key, str(value)])
            print('GENERATING', length, task, flush=True)
            subprocess.run(command, check=True)
            if sum(1 for line in output.open()) != args.samples:
                raise ValueError('Generator omitted cases')
    tokenizers = {name: load_tokenizer(name) for name in ('ministral3-8b', 'qwen3-14b')}
    manifest = dest / 'manifest.jsonl'
    counts = {}
    with manifest.with_suffix('.tmp').open('w') as out:
        for length in args.lengths:
            for task, settings in config.items():
                key = f'ruler_{task}_{length}'
                counts[key] = 0
                for line in (dest / str(length) / task / 'validation.jsonl').open():
                    row = json.loads(line)
                    marker = '\nWhat are all the special magic' if settings['task'] == 'niah' else '\nQuestion:'
                    split = row['input'].rfind(marker)
                    if split < 0:
                        raise ValueError(f'Cannot identify question boundary in {task}')
                    doc, question = row['input'][:split], row['input'][split:].strip()
                    record = dict(task=key, case=str(row['index']), doc=doc, question=question,
                                  docid=sha256(doc.encode()).hexdigest(), refs=row['outputs'],
                                  metric='ruler_any' if settings['task'] == 'qa' else 'ruler_all',
                                  max_tokens=constants.TASKS[settings['task']]['tokens_to_generate'],
                                  lengths={name: len(tokenize(tok, doc)[0]) for name, tok in tokenizers.items()},
                                  raw_sha256=sha256(line.encode()).hexdigest())
                    out.write(json.dumps(record) + '\n')
                    counts[key] += 1
    manifest.with_suffix('.tmp').replace(manifest)
    write_json(dest / 'config.json', dict(revision=REVISION, patch_sha256=sha256(patch.read_bytes()).hexdigest(), lengths=args.lengths, samples=args.samples,
               seed=args.seed, counts=counts, manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
               protocol='Official task generators and string-match metrics; shared Qwen-sized documents; project chat templates; question split from prefix; no supplied answer prefix.'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('download', 'generate'))
    parser.add_argument('--lengths', type=int, nargs='+', default=[4096, 8192, 16384])
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20261212)
    args = parser.parse_args()
    if subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip() != REVISION:
        raise ValueError('RULER checkout revision changed')
    download() if args.command == 'download' else generate(args)


if __name__ == '__main__':
    main()
