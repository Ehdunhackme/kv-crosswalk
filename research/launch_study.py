"""Choose a shared runtime using only private development and start both full suites."""

from collections import Counter
from hashlib import sha256
import argparse
import fcntl
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import time

from common import write_json
from research.report import audit
from research.checkpoint_archive import digest


ROOT_DIR = Path('results/research-v2')
RUNS = ('joint-copy-768', 'described-reference-01')
DIRECTIONS = ('forward', 'reverse')
MANIFESTS = {
    'natural': (Path('.cache/research-v2/natural-development.jsonl'), 312,
                '08cf973108d16f3d93848e58c180c406704f56dc9ff9015fbf54754984a81ed0'),
    'copy': (Path('.cache/research-v2/synthetic-dev-chat512/manifest.jsonl'), 224,
             '5a7e5271c8ce946599f1f2a6f34c8a44f6457caa8cf3b4b328965ffb6e9ed58a'),
}


def pending():
    for run in RUNS:
        for direction in DIRECTIONS:
            folder = ROOT_DIR / run / direction
            for name in ('segmented-study-complete.json', 'complete.json', 'portable.safetensors'):
                if not (folder / name).is_file():
                    yield str(folder / name)
            if run == RUNS[0] and not (folder / 'followup-complete.json').is_file():
                yield str(folder / 'followup-complete.json')


def choose(deltas, ratios):
    # A two-point tolerance is a practical decision threshold. It does not
    # establish statistical equivalence, especially on the smaller choice set.
    return 'segments' if min(deltas) >= -2.0 and median(ratios) < 1 else 'cumsum'


def select():
    evidence, summary, deltas, ratios = {}, {}, [], []
    for path, _, expected in MANIFESTS.values():
        if digest(path) != expected:
            raise ValueError(f'Private manifest changed {path}')
        evidence[str(path)] = expected
    for run in RUNS:
        for direction in DIRECTIONS:
            root = ROOT_DIR / run / direction
            key = run + '/' + direction
            adapter = root / 'portable.safetensors'
            checksum = digest(adapter)
            evidence[str(adapter)] = checksum
            for path in [root / 'complete.json', root / 'segmented-study-complete.json',
                         root / 'segmented-handoff-control/complete.json', root / 'segmented-study.json']:
                evidence[str(path)] = digest(path)
            check = json.loads((root / 'segmented-handoff-control/complete.json').read_text())
            if not (check['complete'] and check['same_answer'] and check['relative_cache_error'] <= 1e-5):
                raise ValueError(f'Portable control failed for {key}')
            entry = summary[key] = {}
            for suite, (manifest, count, _) in MANIFESTS.items():
                reports = {}
                for backend in ('cumsum', 'segments'):
                    folder = root / (('segmented-' if backend == 'segments' else '') + suite + '-development')
                    if suite == 'copy' and backend == 'cumsum' and run == RUNS[1]:
                        folder = root / 'copy-development-512'
                    audit_result = audit(folder, manifest)
                    conf = audit_result['config']
                    arms = ['transfer', 'target', 'source'] + (['empty'] if suite == 'natural' else [])
                    if (not audit_result['complete'] or conf['limit'] or conf['direction'] != direction
                            or conf['adapter_sha256'] != checksum or conf['arms'] != arms
                            or conf['source_chunk'] != 0 or conf['matmul_precision'] != 'high'
                            or audit_result['expected'] != count * len(arms)
                            or (audit_result.get('backend') or {}).get('backend','cumsum') != backend):
                        raise ValueError(f'Incomplete or inconsistent development output in {folder}')
                    path = folder / 'private-audit.json'
                    write_json(path, audit_result)
                    evidence[str(path)] = digest(path)
                    reports[backend] = audit_result
                if reports['cumsum']['config']['native_protocol'] != reports['segments']['config']['native_protocol']:
                    raise ValueError('Native protocols differ between pooling methods')
                differences = {t: scores['transfer']['score'] - reports['cumsum']['tasks'][t]['transfer']['score']
                               for t, scores in reports['segments']['tasks'].items()}
                entry[suite] = differences
                deltas.extend(differences.values() if suite == 'natural' else [mean(differences.values())])
            trials = root / 'segment-control/trials.json'
            evidence[str(trials)] = digest(trials)
            rows = json.loads(trials.read_text())
            if Counter(r['length'] for r in rows) != Counter({4096:4, 16384:4}):
                raise ValueError('Missing paired performance probes')
            raw = [r['backends']['segments']['transfer']['total_ms'] /
                   r['backends']['cumsum']['transfer']['total_ms'] for r in rows]
            if any(not (0 < ratio < float('inf')) for ratio in raw):
                raise ValueError('Invalid paired timings')
            entry['median_segment_to_cumsum_ratio'] = median(raw)
            ratios.extend(raw)
    return dict(candidate_run=RUNS[0], reference_run=RUNS[1], backend=choose(deltas, ratios),
                private_evidence_sha256=evidence, segmented_minus_cumsum_points=summary,
                minimum_gate_delta=min(deltas), pooled_median_time_ratio=median(ratios),
                selector_sha256=digest(Path(__file__)),
                rationale='Fixed pair of methods. Use direct group means for both only when the median paired full-request timing ratio is below one and no method or direction loses more than two points on SQuAD F1, QuALITY accuracy or the mean across 14 synthetic development cells. This practical rule does not establish equivalence. No public test score enters the decision.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    selection = ROOT_DIR / 'selection.json'
    with Path('.cache/research-v2/launch-study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = None
        while missing := list(pending()):
            if missing != previous:
                print('WAITING', len(missing), 'private artifacts', missing, flush=True)
            if not args.wait:
                return
            previous = missing
            time.sleep(45)
        decision = select()
        if selection.exists() and json.loads(selection.read_text()) != decision:
            raise ValueError('Recorded development decision changed')
        write_json(selection, decision)
        print('SELECTED', decision['backend'], flush=True)
        if args.launch:
            subprocess.run([sys.executable, '-u', '-m', 'research.full_study', '--candidate-run', RUNS[0],
                '--reference-run', RUNS[1], '--backend', decision['backend'], '--selection', str(selection),
                '--out', str(ROOT_DIR / 'final-study')], check=True, pass_fds=(lock.fileno(),))


if __name__ == '__main__':
    main()
