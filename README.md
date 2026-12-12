# KV Crosswalk

Can one model read a document and another answer questions about it without rereading the document? KV Crosswalk tests this in both directions between **Ministral 3 8B and Qwen3 14B**. Each direction uses a fitted adapter. Both language models stay frozen.

[Study and results](research/README.md) · [How cache transfer works](research/METHOD.md) · [35 papers and reviewer feedback](research/LITERATURE.md) · [Reproduce the experiments](REPRODUCE.md#expanded-bidirectional-study)

## Can 128 tokens fix a missed lookup?

On a small public sample, the joint map recovered **7 of 16 identifiers forward and 0 of 16 in reverse**. Letting the receiver reread a 128-token window near a unique term in the question raised both scores to **16 of 16**. The same 16 questions were used in both directions.

![Paired scores on 12 UUID lookups, four number lookups and eight HotpotQA questions in each direction](figures/research-v2/quick-anchor.png)

The sender still builds the translated cache before seeing a question. Local repair requires the original text when the question arrives. It replaces the window's keys and values at their original positions. The answer can appear in that window. The median added cost on lookups was 89 ms forward and 78 ms reverse on the H100.

On eight HotpotQA questions the broad matcher cost one correct forward answer, lowering F1 from 60.6 to 48.1. Reverse F1 stayed at 45.8. The optional [identifier filter](research/identifier_repair.py) restricts repair to structured terms. It was added after this test. The chart shows the original matcher.

Points show exact identifier-set accuracy or answer F1. Lines show 95% intervals from 3,000 document resamples. With so few examples, a perfect observed score gives a zero-width bootstrap interval and says little about new questions. [Method and reproduction](research/EXPERIMENTS.md#local-repair-after-the-question-arrives) · [Vector plot](figures/research-v2/quick-anchor.pdf) · [Paired scores](figures/research-v2/quick-anchor.json)

## A comparison with the published approach

With the same native boundary repair, the joint adapter retrieved **45/64 identifiers forward and 29/64 in reverse**. Our independent adaptation of [OneTriangle's published approach](https://onetriangle.ai/blog/cache-transfer) retrieved 0/64 and 1/64. These are private development questions. The code, model pairs and training data differ from OneTriangle's service.

![Both recipes on 536 private questions in each direction. Joint mapping helps identifier retrieval but loses on some word counting tasks.](figures/research-v2/paired-repair.png)

Both methods used the receiver for the first document token and up to 128 final tokens. The joint recipe also changed the training mix, rank and update schedule. It tied the reference on long multiple choice, lost on several word-count tasks and took longer on the 16k timing probe. [Paired estimates and costs](research/EXPERIMENTS.md#results-with-repair) · [Vector figure](figures/research-v2/paired-repair.pdf) · [Data](figures/research-v2/paired-repair.json)

Points show mean task scores. Lines show 95% bootstrap intervals from 3,000 article or document resamples. Each direction includes 256 short questions, 56 long multiple-choice questions and 16 examples per synthetic task and length. All 2,144 outputs count.

## Which tasks work after transfer?

![Both transfer directions on all 224 private questions at 4k and 16k compared with both native models](figures/research-v2/joint-copy-768-private-forward-reverse.png)

At 16k, **Ministral → Qwen** recovered 95.3% of the requested numbers on multi-query lookups. **Qwen → Ministral** recovered 62.5%. When the lookup key and answer were both UUIDs, the forward adapter got 5 of 16 questions right and the reverse adapter missed all 16. Both native models solved all 16. The [error analysis](research/README.md#where-does-retrieval-break) shows how the forward answers failed.

Each point covers 16 private development questions. Lines show 95% document-bootstrap intervals for one training seed. All 1,344 generations count, including 31 forward and 29 reverse transferred answers that reached the 512-token limit. [Vector figure](figures/research-v2/joint-copy-768-private-forward-reverse.pdf) · [Full scores and stricter metrics](figures/research-v2/joint-copy-768-private-forward-reverse.json)

## What changes when keys and values share information?

The two tokenizers can split the same identifier into different pieces. The sender groups pieces that cover the same bytes and maps their cached states into the receiver's layers. In the joint version, the receiver's key and value projections can each read both kinds of sender state. The sender builds this cache before seeing the question.

![Four forward pilots compared with native Qwen on two identifier tasks, short QA and long multiple choice](figures/research-v2/copy-pilot-capacity.png)

On **32 private identifier lookups**, the joint version recovered 23 answers. Separate projections recovered 10 with three source layers and 19 with six. The six-layer version matched the joint mapper's parameter count and scored better on short QA. Native Qwen recovered all 32 identifiers.

Each panel shows 16 development questions after 128 training updates with one seed. The bars give 95% Wilson intervals for retrieval and article-bootstrap intervals for the natural questions. [Vector figure](figures/research-v2/copy-pilot-capacity.pdf) · [Data sources](figures/research-v2/copy-pilot-capacity-provenance.json) · [Paired comparisons and failures](research/EXPERIMENTS.md)

**Benchmark scope.** The large comparison is paused. The native controls finished on 12,961 questions from four public splits. The full transfer and 4,992-question RULER comparisons remain incomplete. Qwen as sender needs extra key states captured during prefill. That requirement affects memory and whether an existing cache can be used.

The [evaluation protocol](research/protocol.md) compares the new adapter with an independent implementation based on [OneTriangle's published method](https://onetriangle.ai/blog/cache-transfer). OneTriangle's reported systems use different model pairs. Our experiments cannot establish a direct win over their service.

## Earlier 430-question benchmark

We tested the frozen adapter on **430 questions across 339 documents**, including Wikipedia passages, fiction and scientific papers. Native Qwen scored higher on all four tasks. Every arm evaluated the same document-and-question pairs. The transferred prefix was built from the document before the receiver read the question. The mapped path used no native retries.

![Four public task scores with 95 percent document-bootstrap intervals](figures/public-quality.png)

| Task | Metric | Questions | Ministral 8B | Mapped Qwen 14B | Native Qwen 14B |
| --- | --- | ---: | ---: | ---: | ---: |
| BoolQ | Yes/no accuracy | 128 | 85.2 | **79.7** | 89.8 |
| HotpotQA | Answer F1 | 128 | 70.0 | **26.0** | 70.7 |
| QuALITY | 4-choice accuracy | 96 | 83.3 | **2.1** | 88.5 |
| LongBench Qasper | Answer F1 | 78 | 33.6 | **2.2** | 39.3 |

The adapter scored **26.0 F1** on HotpotQA, where answering can require combining facts from different paragraphs. Qwen scored **27.1** with just the question and **70.7** when it read the documents itself. On QuALITY, mapped Qwen began only **9 of 96** answers with a recognized option letter. Restricting it to A–D raised its accuracy from **2.1%** to **17.7%**. Native Qwen scored **88.5%** under that same restriction. [Scoring, question-only controls and diagnostic](BENCHMARKS.md#legal-answer-ranking)

### Context length

We kept the evidence passage and question fixed for 48 additional BoolQ items and added unrelated text. From 256 to 4,096 document tokens, mapped accuracy went from **77.1%** to **0.0%**. Native Qwen went from **91.7%** to **91.7%**. At 4,096 tokens, restricting the mapped model to yes/no produced **60.4%** accuracy on the balanced set. [Answer-format diagnostic](BENCHMARKS.md#free-generation-and-restricted-label-selection)

![Accuracy for the same 48 BoolQ questions at five document lengths](figures/context-quality.png)

### Time to first token

At 4,096 tokens the mapped path took **302 ms** versus **249 ms** for native Qwen. Native Qwen had the lower median at every measured length. These are warm, batch-one measurements with both models on one H100 80 GB. They include tokenization, source prefill, mapping, cache import and first-token selection. Network transfer, disk I/O and serving queues are outside the timer.

![Median time to first token and interquartile ranges for three inference paths](figures/first-token-latency.png)

### Exact ID copying

On short dispatch records, Qwen copied **244 of 256** unseen IDs exactly from the mapped cache. When the sender requested a native reread for the 12 IDs missing from their documents, Qwen answered **256 of 256** correctly. Changing the record layout and requested depot reduced those scores to **28/32** and **31/32**. [ID experiment and live retry results](NEAR-PERFECT.md)

## Run a handoff with the earlier checkpoint

Use the forward near-miss checkpoint listed in [CHECKPOINTS.md](CHECKPOINTS.md). On a CUDA machine, run these commands from the source directory. The preparation step installs the pinned runtime and downloads both models.


```bash
bash bin/prepare-direct
ADAPTER=/path/to/forward-near-miss.safetensors

bin/kvx handoff pack --adapter "$ADAPTER" \
  --document examples/manifest.txt --out manifest-cache.safetensors

bin/kvx handoff answer --cache manifest-cache.safetensors \
  --question "What is the confirmation ID for the North depot? Reply with only the exact ID, preserving the case and hyphens."
```

The sender uses both tokenizers to align byte spans and a learned projection to translate source KV into the receiver's layer and head layout. Its first-layer value features help preserve spelling. The receiver loads its own model and reads the question from the imported prefix. Each direction needs its own fitted adapter. The export supports up to 4,096 receiver document tokens with exact tokenizer offsets.

## Verify the numbers

The source archive includes the model outputs, per-request timing trials and selection counts. The public benchmark audit runs on a CPU using Python's standard library.

```bash
python -m bench.report --audit
```

| Research record | Contents |
| --- | --- |
| [Public benchmark evidence](evidence/public-bench/) | Case IDs, generations, scores, choice probabilities, cache controls and individual timing trials |
| [Precision in both directions](PRECISION.md) | Matched tokenizer boundaries, swapped facts and changed record layouts |
| [Earlier adapter experiments](IMPROVEMENTS.md) | Calibration coverage, lexical features and answer supervision |
| [Method and related work](RESEARCH.md) | Architecture, research questions and references |
| [Reproduction guide](REPRODUCE.md) | Model setup, training, evaluation and figure generation |

[Code license](LICENSE) · [Dataset and model attribution](DATA_LICENSE.md)
