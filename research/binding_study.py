"""Queue the exploratory fit and its matched private evaluations."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from common import write_json
from research.checkpoint_archive import digest


def wait_for(folder):
    path = folder / 'completion.json'
    while not (path.exists() and json.loads(path.read_text()).get('complete') is True):
        time.sleep(45)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    args = parser.parse_args()
    root = Path('results/research-v2')
    parent = root / 'joint-copy-768' / args.direction
    out = root / 'binding-192' / args.direction
    out.mkdir(parents=True, exist_ok=True)
    wait_for(parent / 'copy-development')
    cmd = [sys.executable, '-u', '-m']
    adapter = out / 'portable.safetensors'
    common = ['--direction', args.direction]
    fit = ['bin/research-v2','binding', *common]
    export = ['bin/research-v2','portable','export',*common,'--adapter',str(out/'best.safetensors'),
              '--out',str(adapter)]
    commands = [fit, export]
    for key, data in [('copy-development','synthetic-dev-chat512/manifest.jsonl'),
                      ('natural-development','natural-development.jsonl')]:
        manifest = str(Path('.cache/research-v2') / data)
        options = ['--arms','transfer','target','source'] if key == 'copy-development' else []
        commands.append(cmd + ['research.worker', *common, '--manifest', manifest, '--adapter', str(adapter),
            '--reuse-native',str(parent/key),'--source-chunk','0','--matmul-precision','high',
            '--out',str(out/key), *options])
        cluster = 'docid' if key == 'copy-development' else 'article'
        commands.append(cmd + ['research.compare_runs','--candidate',str(out/key),'--reference',str(parent/key),
            '--manifest',manifest,'--out',str(out/(key+'-paired.json')),'--cluster',cluster])
    tracked = [Path('research') / (x+'.py') for x in ('binding','binding_study','train','execution','runtime',
               'copy_curriculum','evaluate','inference','compare_runs','report','portable','worker')]
    config = dict(commands=commands, parent_sha256=digest(parent/'best.safetensors'),
                  code_sha256={str(p):digest(p) for p in tracked})
    plan = out / 'binding-plan.json'
    if plan.exists() and json.loads(plan.read_text()) != config:
        raise ValueError('Binding study changed')
    write_json(plan, config)
    for i, command in enumerate(commands):
        if i == 4:
            wait_for(parent / 'natural-development')
        if any(digest(Path(k)) != v for k,v in config['code_sha256'].items()):
            raise ValueError('Study code changed')
        print('BINDING',command,flush=True)
        subprocess.run(command,check=True)
    write_json(out/'binding-complete.json',dict(complete=True,plan_sha256=digest(plan)))


if __name__ == '__main__':
    main()
