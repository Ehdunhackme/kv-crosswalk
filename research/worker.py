"""Resume finite evaluation slices so queued experiments can share one GPU."""

import argparse
import os
import signal
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slice-seconds", type=int, default=600)
    parser.add_argument("--backend", choices=("cumsum", "segments"), default="cumsum")
    args, evaluation = parser.parse_known_args()
    if not evaluation or args.slice_seconds <= 0:
        parser.error("Provide evaluation arguments and a positive slice duration")
    operation = "segmented_evaluate" if args.backend == "segments" else "evaluate"
    command = [
        "bin/research-v2",
        operation,
        *evaluation,
        "--yield-seconds",
        str(args.slice_seconds),
    ]
    child = None

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while True:
            child = subprocess.Popen(command, start_new_session=True)
            code = child.wait()
            if code == 75:
                print("SLICE SAVED; rejoining the experiment queue", flush=True)
                continue
            raise SystemExit(code)
    finally:
        # Wait outside the signal handler: Popen.wait may already hold its lock.
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            child.wait()


if __name__ == "__main__":
    main()
