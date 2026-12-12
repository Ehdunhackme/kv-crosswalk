# KV Crosswalk figures

[Soft alignment](#soft-alignment) · [Joint cache transfer](#joint-cache-transfer) · [Adapter diagnostics](#adapter-diagnostics) · [Original benchmark](#original-benchmark)

[Back to the project](../README.md)

## Soft alignment

[Pilot report](../research/SOFT.md) · [Scores and timing trials](../evidence/soft-v3.json) · [Figure inputs](research-v2/soft-provenance.json)

The two directions used the same 14 questions. Separate synthetic documents supplied the prefix timings. Rebuild these five plots and the earlier first-token chart with `python -m research.plot_soft`.

### ID retrieval and HotpotQA

![ID retrieval and HotpotQA](research-v2/soft-quality.png)

Both repairs recovered eight of eight IDs in each direction. Lines show 95% document bootstrap intervals. Each row contains two to six questions. [PDF](research-v2/soft-quality.pdf) · [SVG](research-v2/soft-quality.svg) · [PNG](research-v2/soft-quality.png)

### Tokens reread and time spent on repair

![Tokens reread and time spent on repair](research-v2/soft-repair.png)

Markers show medians and lines show ranges. Adaptive repair reread a median of 160 tokens per ID. Its timing includes the question pass, even when the receiver skipped repair. [PDF](research-v2/soft-repair.pdf) · [SVG](research-v2/soft-repair.svg) · [PNG](research-v2/soft-repair.png)

### Attention and readout errors during fitting

![Attention and readout errors during fitting](research-v2/soft-training.png)

The 24 updates alternate between natural text, short registries and long registries. Each point measures a different training document. [PDF](research-v2/soft-training.pdf) · [SVG](research-v2/soft-training.svg) · [PNG](research-v2/soft-training.png)

### Time to build a prefix and attention divergence

![Time to build a prefix and attention divergence](research-v2/soft-prefix.png)

Markers show median latency and mean attention KL. Lines span four trials. Each panel has its own scale. Timing ends before the question arrives. [PDF](research-v2/soft-prefix.pdf) · [SVG](research-v2/soft-prefix.svg) · [PNG](research-v2/soft-prefix.png)

### Triton projection speed and numerical error

![Triton projection speed and numerical error](research-v2/soft-kernel.png)

The left panel divides PyTorch time by Triton time for a single layer. Values above one favor Triton. The right panel measures relative L2 error against PyTorch on a log scale. [PDF](research-v2/soft-kernel.pdf) · [SVG](research-v2/soft-kernel.svg) · [PNG](research-v2/soft-kernel.png)

## Joint cache transfer

[Bidirectional study](../research/README.md) · [Experiment details](../research/EXPERIMENTS.md) · [Timing trials](../evidence/segmented-timing/)

These experiments use the earlier joint adapter. The local repair experiment uses the question to select a window. Fixed repair happens before the question arrives.

### Time to first token

![Time to first token](research-v2/segmented-ttft.png)

Lines show medians over 16 requests at each length. Shading covers the middle 50%. Both axes use logarithmic scales. These requests used no repair. [PDF](research-v2/segmented-ttft.pdf) · [SVG](research-v2/segmented-ttft.svg) · [PNG](research-v2/segmented-ttft.png)

### Local repair after the question arrives

![Local repair after the question arrives](research-v2/quick-anchor.png)

Each direction used 16 ID lookups and eight HotpotQA questions. The repair recovered all IDs but hurt forward QA. [PDF](research-v2/quick-anchor.pdf) · [SVG](research-v2/quick-anchor.svg) · [PNG](research-v2/quick-anchor.png)

### Joint and separate KV maps with fixed repair

![Joint and separate KV maps with fixed repair](research-v2/paired-repair.png)

The two training recipes used the same repair budget. These development runs covered 536 questions per method and direction. [PDF](research-v2/paired-repair.pdf) · [SVG](research-v2/paired-repair.svg) · [PNG](research-v2/paired-repair.png)

### Retrieval, tracing and counting in both directions

![Retrieval, tracing and counting in both directions](research-v2/joint-copy-768-private-forward-reverse.png)

The joint adapter, native sender and native receiver answer the same private development questions. [PDF](research-v2/joint-copy-768-private-forward-reverse.pdf) · [SVG](research-v2/joint-copy-768-private-forward-reverse.svg) · [PNG](research-v2/joint-copy-768-private-forward-reverse.png)

### Forward development scores

![Forward development scores](research-v2/joint-copy-768-private-forward.png)

The forward study covers 224 questions at 4k and 16k. [PDF](research-v2/joint-copy-768-private-forward.pdf) · [SVG](research-v2/joint-copy-768-private-forward.svg) · [PNG](research-v2/joint-copy-768-private-forward.png)

### Individual UUID lookups

![Individual UUID lookups](research-v2/joint-forward-uuid-errors.png)

Each symbol represents one generated answer. The hardest forward condition asks for one UUID among many keys at 16k. [PDF](research-v2/joint-forward-uuid-errors.pdf) · [SVG](research-v2/joint-forward-uuid-errors.svg) · [PNG](research-v2/joint-forward-uuid-errors.png)

## Adapter diagnostics

[Development experiments](../research/README.md) · [Method](../research/METHOD.md)

### Continuation distillation

![Continuation distillation](research-v2/development-kl.png)

Each checkpoint uses the same 32 development cases to measure divergence from the receiver. [PDF](research-v2/development-kl.pdf) · [SVG](research-v2/development-kl.svg) · [PNG](research-v2/development-kl.png)

### Three ways to map the cache

![Three ways to map the cache](research-v2/copy-pilot-comparison.png)

Separate KV maps, joint KV features and token identity features share a 128-update training budget. [PDF](research-v2/copy-pilot-comparison.pdf) · [SVG](research-v2/copy-pilot-comparison.svg) · [PNG](research-v2/copy-pilot-comparison.png)

### Controlling for projection size

![Controlling for projection size](research-v2/copy-pilot-capacity.png)

A six-layer adapter with separate keys and values matches the input width of the three-layer joint adapter. [PDF](research-v2/copy-pilot-capacity.pdf) · [SVG](research-v2/copy-pilot-capacity.svg) · [PNG](research-v2/copy-pilot-capacity.png)

### Replacing keys or values in both directions

![Replacing keys or values in both directions](research-v2/copy-diagnostic-forward-reverse.png)

Substituting native cache entries requires a full receiver prefill. The comparison helps isolate copying failures. [PDF](research-v2/copy-diagnostic-forward-reverse.pdf) · [SVG](research-v2/copy-diagnostic-forward-reverse.svg) · [PNG](research-v2/copy-diagnostic-forward-reverse.png)

### Forward cache substitutions

![Forward cache substitutions](research-v2/copy-diagnostic-forward.png)

Layerwise error and UUID retrieval after replacing selected parts of the forward cache. [PDF](research-v2/copy-diagnostic-forward.pdf) · [SVG](research-v2/copy-diagnostic-forward.svg) · [PNG](research-v2/copy-diagnostic-forward.png)

## Original benchmark

[430-question benchmark](../BENCHMARKS.md) · [Source results](../evidence/public-bench/summary.json)

This earlier study used a different adapter and evaluation protocol.

### Public QA scores

![Public QA scores](public-quality.png)

BoolQ, HotpotQA, QuALITY and Qasper scores with document bootstrap intervals. [PDF](public-quality.pdf) · [SVG](public-quality.svg) · [PNG](public-quality.png)

### Answer format and label ranking

![Answer format and label ranking](label-ranking.png)

Free generation, legal-label accuracy and format compliance on multiple-choice tasks. [PDF](label-ranking.pdf) · [SVG](label-ranking.svg) · [PNG](label-ranking.png)

### Accuracy by context length

![Accuracy by context length](context-quality.png)

Matched comparisons across document lengths. [PDF](context-quality.pdf) · [SVG](context-quality.svg) · [PNG](context-quality.png)

### Original first-token timings

![Original first-token timings](first-token-latency.png)

First-token latency for the original adapter and native models. [PDF](first-token-latency.pdf) · [SVG](first-token-latency.svg) · [PNG](first-token-latency.png)
