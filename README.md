<h1 align="center">KV Crosswalk</h1>

<p align="center">
  Cross-tokenizer KV cache transfer between <strong>Ministral 3 8B</strong> and <strong>Qwen3 14B</strong>
</p>

<p align="center">
  <a href="research/METHOD.md">Method</a> ·
  <a href="REPRODUCE.md#expanded-bidirectional-study">GPU setup</a> ·
  <a href="research/EXPERIMENTS.md">Results</a> ·
  <a href="#adapter-diagnostics">Diagnostics</a> ·
  <a href="figures/README.md">All figures</a> ·
  <a href="research/LITERATURE.md">Papers</a>
</p>

Ministral reads a document once. Qwen answers questions using a translated copy of Ministral’s KV cache, even when their tokenizers split words differently. Each direction has its own learned adapter. Both language models stay frozen.

On 16 lookups at 16k context, each model had to find one UUID using another as the key. Both models got 16/16 when they read the text themselves. With a translated cache, Qwen got **5/16** and Ministral got **0/16**. [Error analysis](research/README.md#where-does-retrieval-break)

## Inspect the results

Print the saved scores and timing results with Python 3.10+ and the standard library.

```bash
git clone https://github.com/Ehdunhackme/kv-crosswalk.git
cd kv-crosswalk
python examples/results.py
```

For GPU inference, [download the models and fit the adapters](REPRODUCE.md#expanded-bidirectional-study). Weights are separate from this repository.

## Repairing a missed lookup

When the original text is available, the receiver can use the question to find a unique term in the document. It rereads a 128-token window around that term and replaces just those cache entries. The answer can appear inside the window.

On a separate sample of 12 UUID and 4 number lookups, repair raised exact matches from **7/16 to 16/16** for Ministral → Qwen and **0/16 to 16/16** in reverse. Median repair time was 88.5 ms and 77.5 ms, respectively.

The same rule turned one correct HotpotQA answer into a wrong one. Across eight questions, forward F1 fell from 60.6 to 48.1. Reverse F1 stayed at 45.8.

![Lookup accuracy and HotpotQA F1 before and after local repair in each direction](figures/research-v2/quick-anchor.png)

Bars show 95% intervals from 3,000 document resamples. With all answers correct or all wrong, the interval collapses to a point even on a tiny sample. A [separate pilot](research/SOFT.md) tests a stricter identifier filter.

[Paired scores](figures/research-v2/quick-anchor.json) · [Vector plot](figures/research-v2/quick-anchor.pdf) · [Sampling and scoring](research/EXPERIMENTS.md#local-repair-after-the-question-arrives)

## Time to first token

At 16k tokens, the biggest savings came when the sender had already read the document. Starting from scratch, Qwen → Ministral took more than twice as long as running Ministral alone.

![Time to first token from 256 to 16k tokens. Full transfer catches up to native Qwen near 8k. Cached transfer is faster than native Ministral at every measured length.](figures/research-v2/segmented-ttft.png)

Lines show medians and shading covers the middle 50% of requests. Both axes use logarithmic scales. [PDF](figures/research-v2/segmented-ttft.pdf) · [SVG](figures/research-v2/segmented-ttft.svg)

| Direction | Native | Full transfer | Cached sender |
| --- | ---: | ---: | ---: |
| Ministral → Qwen | 1,079 ms | 988 ms (1.09×) | 325 ms (3.32×) |
| Qwen → Ministral | 646 ms | 1,362 ms (0.47×) | 266 ms (2.43×) |

Medians over 16 requests per direction on one H100 80 GB, batch size one. Both transfer paths include mapping and receiver inference. Only full transfer includes sender prefill. Ratios compare medians. [Timing trials](evidence/segmented-timing/) exclude repair, disk I/O and network transport.

## How the adapter works

1. **Align tokens.** Both tokenizers mark byte boundaries in the document. Between consecutive shared boundaries, the adapter averages the sender states. Receiver tokens in the same group start with identical features.
2. **Translate the cache.** Each receiver layer uses keys and values from three nearby sender layers. The adapter predicts both outputs jointly, then applies the receiver’s key normalization and rotary positions. Qwen as sender requires extra key states captured before normalization.
3. **Fit the map.** Ridge regression initializes the projections. A low-rank update trains them to match the receiver’s next-token probabilities on natural text, questions and generated copying tasks.

[Alignment code](research/segment_runtime.py) · [Training loop](research/train.py) · [Cache handoff](research/portable.py)

## Fixed repair comparison

In a development experiment, both methods recomputed the first document token and up to 128 final tokens before seeing the question. Each cell compares the joint adapter with our independent adaptation of [OneTriangle’s published method](https://onetriangle.ai/blog/cache-transfer), in that order.

| Direction | UUIDs correct | SQuAD F1 |
| --- | ---: | ---: |
| Ministral → Qwen | 45/64 vs 0/64 | 77.0 vs 74.3 |
| Qwen → Ministral | 29/64 vs 1/64 | 65.2 vs 60.9 |

The methods tied on QuALITY. The joint adapter lost on several word-count tasks. Training mix, rank and update schedule also differed, so the scores reflect the whole training recipe. [All tasks](research/EXPERIMENTS.md#results-with-repair) · [Paired estimates](figures/research-v2/paired-repair.json)

<details open>
<summary>Compare all 16 tasks in both directions</summary>

![Joint and separate KV maps across QA, copying, variable tracing and word counting with fixed repair](figures/research-v2/paired-repair.png)

[PDF](figures/research-v2/paired-repair.pdf) · [SVG](figures/research-v2/paired-repair.svg)

</details>

<details open>
<summary>Repair cost, training curves, prefix timings and GPU kernel results</summary>

### What the receiver reread

![Median and range of reread tokens and added time for adaptive repair](figures/research-v2/soft-repair.png)

The router spent time examining each question even when it skipped repair. Bars show the observed range.

### Training on longer documents

![Attention divergence and readout error over 24 updates for natural text and two lengths of UUID registries](figures/research-v2/soft-training.png)

Each point represents a different training document. The largest forward errors occurred on long UUID registries.

### Building a prefix

![Prefix latency and attention divergence for the joint map and two soft alignment implementations](figures/research-v2/soft-prefix.png)

Four 16k+ documents per direction. Markers show median time and mean attention divergence. Bars span the observed range. Timing ends before question processing and repair. Each panel has its own scale.

### Fused projection

![Triton projection speedup over PyTorch and relative L2 error with and without key normalization](figures/research-v2/soft-kernel.png)

Points right of the dashed line favor Triton. At 16k the fused layer was faster with key normalization and slightly slower without it.

[Experimental figures and vector downloads](figures/README.md#soft-alignment) · [Methods and measurements](research/SOFT.md)

</details>

[Run the pilot](research/SOFT.md#run-the-pilot) · [Per-question results](evidence/soft-v3.json) · [Full evaluation plan (paused)](research/EXPERIMENTS.md#original-full-evaluation-plan-paused)

## Adapter diagnostics

[Development experiments](research/README.md) · [Method](research/METHOD.md)

<details open>
<summary>Training, adapter design and cache substitutions</summary>

### Continuation distillation

![Continuation KL falls in both directions over 384 updates](figures/research-v2/development-kl.png)

Each checkpoint used the same 32 development cases. After 384 updates, the receiver’s next-token predictions with a translated cache were closer to its native predictions. The next test asks whether it could copy an entire ID. [PDF](figures/research-v2/development-kl.pdf) · [SVG](figures/research-v2/development-kl.svg) · [PNG](figures/research-v2/development-kl.png)

### Three ways to map the cache

![Three adapter designs compared with native Qwen on UUID retrieval, short QA and long multiple-choice questions](figures/research-v2/copy-pilot-comparison.png)

After 128 updates, the joint map recovered **23/32 UUIDs**. Separate key and value maps recovered 10/32, and the adapter with token identity features recovered 13/32. Each task in the figure has 16 questions. [PDF](figures/research-v2/copy-pilot-comparison.pdf) · [SVG](figures/research-v2/copy-pilot-comparison.svg) · [PNG](figures/research-v2/copy-pilot-comparison.png)

### Controlling for projection size

![A six-layer separate map recovers more UUIDs than a three-layer separate map but fewer than the joint map](figures/research-v2/copy-pilot-capacity.png)

The joint map reads both keys and values from three sender layers. Giving the separate maps six layers matched the input width and narrowed the gap to **19/32 versus 23/32**. The six-layer maps scored higher on short QA. [PDF](figures/research-v2/copy-pilot-capacity.pdf) · [SVG](figures/research-v2/copy-pilot-capacity.svg) · [PNG](figures/research-v2/copy-pilot-capacity.png)

### Replacing keys or values in both directions

![Native keys alone recover eight forward and two reverse UUIDs. Native values alone recover none.](figures/research-v2/copy-diagnostic-forward-reverse.png)

We tested an earlier adapter trained without copying examples. Replacing only its keys with the receiver’s own keys recovered **8/16** IDs forward and **2/16** in reverse. Replacing only the values recovered none. These substitutions require a full receiver prefill. [PDF](figures/research-v2/copy-diagnostic-forward-reverse.pdf) · [SVG](figures/research-v2/copy-diagnostic-forward-reverse.svg) · [PNG](figures/research-v2/copy-diagnostic-forward-reverse.png)

### Forward cache substitutions

![Forward results enlarged to show relative cache error across 40 Qwen layers alongside exact retrieval](figures/research-v2/copy-diagnostic-forward.png)

A closer look at the same forward run shows why reconstruction error can be misleading. Values had larger relative errors across the layers, yet replacing the keys helped retrieval more. [PDF](figures/research-v2/copy-diagnostic-forward.pdf) · [SVG](figures/research-v2/copy-diagnostic-forward.svg) · [PNG](figures/research-v2/copy-diagnostic-forward.png)

</details>

[Earlier 430-question benchmark](BENCHMARKS.md) · [MIT license](LICENSE) · [Data and model credits](DATA_LICENSE.md)
