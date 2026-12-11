"""Resume finite evaluation slices so queued experiments can share one GPU."""

import argparse
import os
import signal
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--slice-seconds', type=int, default=600)
    args, evaluation = parser.parse_known_args()
    if not evaluation or args.slice_seconds <= 0:
        parser.error('Provide evaluation arguments and a positive slice duration')
    command = ['bin/research-v2', 'evaluate', *evaluation, '--yield-seconds', str(args.slice_seconds)]
    child = None

    def stop(signum, frame):
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while True:
        child = subprocess.Popen(command, start_new_session=True)
        code = child.wait()
        if code == 75:
            print('SLICE SAVED; rejoining the experiment queue', flush=True)
            continue
        raise SystemExit(code)


if __name__ == '__main__':
    main()
