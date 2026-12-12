# Project guide

[Run the experiments](../REPRODUCE.md) · [Browse the figures](../figures/README.md) · [Model and data credits](../DATA_LICENSE.md)

| Task | Start here |
| --- | --- |
| Inspect saved results on CPU | [examples/results.py](../examples/results.py) |
| Follow the current transfer pipeline | [Method](../research/METHOD.md) and [research/](../research/) |
| Train or evaluate an adapter | [Experiment commands](../research/README.md) and `bin/research-v2 --help` |
| Try the experimental attention adapter | [Soft alignment](../research/SOFT.md) |
| Reproduce the original 430-question benchmark | [Benchmark](../BENCHMARKS.md) and [bench/](../bench/) |
| Export a cache or answer from a saved packet | [Handoff](../direct/handoff.py) and [checkpoints](CHECKPOINTS.md) |
| Review published scores | [Evidence](../evidence/) and [experiment log](../research/EXPERIMENTS.md) |

## Local checks

Run from the repository root with Python 3.10 or newer. The following checks use the standard library and the saved results.

```bash
python -m unittest tests.test_experiments bench.test_scoring direct.test_alignment
python -m direct.verify_evidence evidence
python -m direct.precision_report --audit
python -m direct.contrast_report --audit
python -m bench.report --audit
```

For the complete suite, use the [Linux research environment](../REPRODUCE.md#expanded-bidirectional-study) and run `python -m unittest discover`. Some tests import the pinned model utilities. The experiment runners record source hashes to check resumed runs. Use a fresh run directory when changing the code behind a recorded hash.

## Earlier studies

- [Token boundaries](RESEARCH.md) and the [project brief](kv-crosswalk-brief.pdf)
- [Paired preferences](protocol.md) and [conflicting inputs](conflict_protocol.md)
- [Adapter improvements](IMPROVEMENTS.md), [ID precision](PRECISION.md) and the [held-out copying test](NEAR-PERFECT.md)
