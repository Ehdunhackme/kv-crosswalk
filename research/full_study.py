"""Complete both public suites for a frozen candidate and described reference."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time


SUITES = {
    'public': (Path('.cache/research-v2/full-manifest.jsonl'),
               Path('.cache/research-v2/subgroups.jsonl'), 12961),
    'ruler': (Path('.cache/research-v2/ruler/manifest.jsonl'),
              Path('.cache/research-v2/ruler/subgroups.jsonl'), 4992),
}


def validate_manifests():
    result = {}
    for suite, (path, groups, expected) in SUITES.items():
        counts, identities = Counter(), set()
        for line in path.open():
            row = json.loads(line)
            identity = (row['task'], row['case'])
            if identity in identities:
                raise ValueError(f'Duplicate benchmark case: {identity}')
            identities.add(identity)
            counts[row['task']] += 1
            if suite == 'ruler' and row.get('max_tokens') != 512:
                raise ValueError('Full RULER requires the fixed 512-token allowance')
        if len(identities) != expected:
            raise ValueError(f'Incomplete {suite} manifest')
        if suite == 'public' and counts != Counter(boolq=3270, hotpot=7405, quality=2086, qasper=200):
            raise ValueError('Public split counts differ from the declared study')
        if suite == 'ruler' and (len(counts) != 39 or set(counts.values()) != {128}
                                or {name.rsplit('_', 1)[1] for name in counts} != {'4096', '8192', '16384'}):
            raise ValueError('RULER task/length grid changed')
        metadata = json.loads(groups.with_suffix('.config.json').read_text())
        digest = sha256(path.read_bytes()).hexdigest()
        declared = {'public': '6cd24816f6442b34a2643a48d395bb6358f7d868d6a5f30759d9b4764f3040e6',
                    'ruler': '4d1ef5b5e28130a243267edf013d860654cb9099159a71ceff6896f980342332'}
        if digest != declared[suite]:
            raise ValueError(f'{suite} inputs differ from the frozen benchmark manifest')
        if metadata['manifest_sha256'] != digest or metadata['sidecar_sha256'] != sha256(groups.read_bytes()).hexdigest():
            raise ValueError('Subgroup definitions do not match the benchmark')
        result[suite] = dict(questions=expected, tasks=dict(counts), manifest_sha256=digest,
                             subgroup_sha256=metadata['sidecar_sha256'])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate-run', required=True)
    parser.add_argument('--reference-run', default='described-reference-01')
    parser.add_argument('--backend', choices=('cumsum', 'segments'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True,
                        help='A recorded method/backend decision from completed private evaluations')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    data = validate_manifests()
    runs = {'candidate': args.candidate_run, 'reference': args.reference_run}
    python = [sys.executable, '-u', '-m']
    commands = []
    checkpoints = {}
    timing_subdirectory = 'segmented-timing' if args.backend == 'segments' else 'timing'
    timing_operation = 'segmented_timing' if args.backend == 'segments' else 'timing'
    for run in runs.values():
        for direction in ('forward', 'reverse'):
            folder = Path('results/research-v2') / run / direction
            commands.append(dict(kind='timing', command=['bin/research-v2', timing_operation,
                '--direction', direction, '--adapter', str(folder / 'portable.safetensors'),
                '--out', str(folder / timing_subdirectory), '--source-chunk', '0', '--matmul-precision', 'high']))
            commands.append(dict(kind='workload', command=['bin/research-v2', 'workload_timing',
                '--direction', direction, '--adapter', str(folder / 'portable.safetensors'),
                '--backend', args.backend, '--out', str(folder / ('workload-' + args.backend))]))
    for suite, (manifest, groups, _) in SUITES.items():
        for method, run in runs.items():
            for direction in ('forward', 'reverse'):
                adapter = Path('results/research-v2') / run / direction / 'portable.safetensors'
                destination = args.out / method / direction / suite
                if method == 'candidate' and direction == 'forward':
                    native = Path('results/research-v2') / ('native-public' if suite == 'public' else 'native-ruler')
                else:
                    native = args.out / 'candidate' / ('forward' if method == 'candidate' else direction) / suite
                command = python + ['research.worker', '--slice-seconds', '600', '--backend', args.backend,
                    '--direction', direction, '--adapter', str(adapter), '--manifest', str(manifest),
                    '--out', str(destination), '--reuse-native', str(native), '--source-chunk', '0',
                    '--matmul-precision', 'high']
                commands.append(dict(kind='evaluate', suite=suite, method=method, direction=direction,
                                     requires_complete=str(native), command=command))
                checkpoints[str(adapter)] = None
        for method in runs:
            forward, reverse = (args.out / method / d / suite for d in ('forward', 'reverse'))
            summary = args.out / method / (suite + '-summary.json')
            commands.append(dict(kind='audit', command=python + ['research.report', '--forward', str(forward),
                '--reverse', str(reverse), '--manifest', str(manifest), '--out', str(summary)]))
            commands.append(dict(kind='subgroups', command=python + ['research.subgroup_report',
                '--forward', str(forward), '--reverse', str(reverse), '--manifest', str(manifest),
                '--subgroups', str(groups), '--out', str(args.out / method / (suite + '-subgroups.json'))]))
            plot = python + ['research.plot_full' if suite == 'public' else 'research.plot_ruler',
                 '--summary', str(summary), '--out', str(args.out / method / 'figures')]
            if suite == 'public':
                plot += ['--timing', str(Path('results/research-v2') / runs[method]),
                         '--timing-subdirectory', timing_subdirectory]
            commands.append(dict(kind='plot', command=plot))
            if suite == 'ruler':
                for direction, folder in [('forward', forward), ('reverse', reverse)]:
                    commands.append(dict(kind='retrieval', command=python + ['research.needle_audit',
                        '--folder', str(folder), '--manifest', str(manifest),
                        '--out', str(args.out / method / direction / 'retrieval.json')]))
        for direction in ('forward', 'reverse'):
            commands.append(dict(kind='compare', command=python + ['research.compare_runs',
                '--candidate', str(args.out / 'candidate' / direction / suite),
                '--reference', str(args.out / 'reference' / direction / suite), '--manifest', str(manifest),
                '--out', str(args.out / f'{suite}-{direction}-comparison.json')]))
    if args.dry_run:
        print(json.dumps(dict(data=data, commands=commands, note='Plan only; does not verify fitted checkpoints or completed evaluations.'), indent=2))
        return
    selection = json.loads(args.selection.read_text())
    for key, expected in (('candidate_run', args.candidate_run), ('reference_run', args.reference_run), ('backend', args.backend)):
        if selection[key] != expected:
            raise ValueError(f'Selection and execution differ: {key}')
    if not selection.get('private_evidence_sha256'):
        raise ValueError('Selection must name the completed private evidence used for the decision')
    for name, digest in selection['private_evidence_sha256'].items():
        if sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Private selection evidence changed: {name}')
    for name in checkpoints:
        folder = Path(name).parent
        if not (folder / 'complete.json').exists():
            raise ValueError(f'Fit incomplete: {folder}')
        if args.backend == 'segments':
            ready = folder / 'segmented-study-complete.json'
            if not ready.exists() or json.loads(ready.read_text()).get('complete') is not True:
                raise ValueError(f'Finish the segmented private controls before the full study: {folder}')
        checkpoints[name] = sha256(Path(name).read_bytes()).hexdigest()
    tracked = [Path('research') / (name + '.py') for name in
               ('full_study', 'worker', 'evaluate', 'segmented', 'segment_runtime', 'runtime', 'execution',
                'fast_runtime', 'token_features', 'inference', 'report', 'subgroup_report', 'compare_runs',
                'plot_full', 'plot_ruler', 'plot', 'plot_comparison', 'needle_audit', 'metrics', 'workload_timing')]
    tracked += [Path('bench/scoring.py'), args.selection]
    hashes = {str(p): sha256(p.read_bytes()).hexdigest() for p in tracked}
    record = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  data=data, commands=commands, adapter_sha256=checkpoints, code_sha256=hashes,
                  selection_sha256=sha256(args.selection.read_bytes()).hexdigest())
    args.out.mkdir(parents=True, exist_ok=True)
    plan = args.out / 'study-plan.json'
    if plan.exists() and json.loads(plan.read_text()) != record:
        raise ValueError('Full study plan changed')
    plan.write_text(json.dumps(record, indent=2) + '\n')
    for index, stage in enumerate(commands):
        dependency = stage.get('requires_complete')
        if dependency:
            complete = Path(dependency) / 'completion.json'
            while not (complete.exists() and json.loads(complete.read_text()).get('complete') is True):
                time.sleep(30)
        for name, digest in {**hashes, **checkpoints}.items():
            if sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Frozen full-study input changed: {name}')
        if stage['kind'] == 'timing':
            command = stage['command']
            folder = Path(command[command.index('--out') + 1])
            if (folder / 'trials.json').exists():
                config = json.loads((folder / 'config.json').read_text())
                trials = json.loads((folder / 'trials.json').read_text())
                if (config['adapter_sha256'] != checkpoints[command[command.index('--adapter') + 1]]
                        or config['cases'] != 16 or config['lengths'] != [256, 512, 1024, 2048, 4096, 8192, 16384]
                        or Counter(t['length'] for t in trials) != Counter({k:16 for k in config['lengths']})
                        or (folder / 'backend-spec.json').exists() != (args.backend == 'segments')):
                    raise ValueError('Existing timing trials differ from the selected protocol')
                print('TIMING REUSED', folder, flush=True)
                continue
        print('FULL STUDY', index + 1, '/', len(commands), stage['command'], flush=True)
        subprocess.run(stage['command'], check=True)
        (args.out / 'stage.json').write_text(json.dumps(dict(completed_stage=index + 1, total=len(commands))) + '\n')
    subprocess.run(python + ['research.plot_comparison', '--study', str(args.out)], check=True)
    (args.out / 'complete.json').write_text(json.dumps(dict(complete=True,
        plan_sha256=sha256(plan.read_bytes()).hexdigest(),
        note='All declared outputs audited and figures rendered. Visual inspection and interpretation remain separate delivery checks.')) + '\n')


if __name__ == '__main__':
    main()
