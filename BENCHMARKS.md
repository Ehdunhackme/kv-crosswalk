# Earlier public benchmark results

This page preserves the original 430-question evaluation. The expanded bidirectional study is tracked in [research/README.md](research/README.md).

KV Crosswalk maps a Ministral 3 8B document cache into Qwen3 14B. These runs use one frozen checkpoint, the original complete public documents and no native retries. Each answer uses greedy decoding with a 32-token limit. Dataset item IDs, document fingerprints, output text and scores are available per item. [Raw evidence](evidence/public-bench/) · [Fixed protocol](bench/protocol.md) · [Run instructions](REPRODUCE.md)

## Public splits and coverage

The export supports 4,096 Qwen document tokens. A document must fit the cap and both tokenizers must provide contiguous offsets so the mapper can align its bytes. The runner counts length exclusions first. It samples by a deterministic hash and limits each text to four questions. Exclusion counts below are questions. The last column gives the number of distinct selected documents.

| Evaluation split | Available | Over cap or empty | Ambiguous offsets | Eligible | Tested | Documents |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BoolQ validation | 3270 | 0 | 135 | 3135 | 128 | 128 |
| HotpotQA distractor validation | 7405 | 0 | 1506 | 5899 | 128 | 128 |
| QuALITY v1.0.1 dev | 2086 | 1531 | 57 | 498 | 96 | 27 |
| LongBench v1 Qasper test | 200 | 122 | 0 | 78 | 78 | 56 |

BoolQ uses the supplied passage. HotpotQA includes titles and all distractor paragraphs. QuALITY preserves the story and presents its four choices in the question suffix. Qasper preserves the full paper context provided by LongBench. All arms receive task-equivalent instructions using their own tokenizer and chat layout. The Qwen question-only control gets the same question with an empty document. These are subset scores under project prompts. Across the 339 distinct public documents, no full document matched any of the 2,944 adapter-training texts, including after case and whitespace normalization. This check covers the adapter training data. [Overlap audit](evidence/public-bench/overlap.json)

## Answer quality

BoolQ and QuALITY score a recognized leading yes/no or A–D label. HotpotQA scores normalized answer token F1, including its yes/no/noanswer rule. Qasper uses the best token F1 across references. The point estimate averages questions. The paired percentile intervals resample whole documents 3,000 times.

| Task | Qwen question only | Native 8B | Mapped 14B | Native 14B | Mapped minus native 14B (95% interval) | Qwen tokens, median [range] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BoolQ | 68.0 | 85.2 | 79.7 | 89.8 | -10.2 [-17.2, -3.1] | 114 [21, 555] |
| HotpotQA | 27.1 | 70.0 | 26.0 | 70.7 | -44.7 [-53.2, -35.9] | 1,344 [190, 2,510] |
| QuALITY | 50.0 | 83.3 | 2.1 | 88.5 | -86.5 [-93.0, -78.2] | 2,766 [2,257, 3,943] |
| LongBench Qasper | 9.2 | 33.6 | 2.2 | 39.3 | -37.0 [-43.4, -30.5] | 3,116 [1,909, 3,926] |

![Public benchmark scores with 95 percent document-bootstrap intervals](figures/public-quality.png)

## Legal-answer ranking

This follow-up diagnostic was added after some early QuALITY generations failed to emit a choice. It selects the legal label with the greatest first-token probability, summing the two tested capitalization variants. It uses the same items and prompt as free generation. Ranking can recover the preferred option even when the model puts almost all its probability on other words.

| Task | Native 8B accuracy | Mapped 14B accuracy | Native 14B accuracy | Qwen question only | Mapped median probability on any legal label |
| --- | ---: | ---: | ---: | ---: | ---: |
| BoolQ | 85.2 | 79.7 | 89.8 | 68.0 | 1e+02% |
| QuALITY | 83.3 | 17.7 | 88.5 | 50.0 | 1% |

As a receiver control, Qwen generated the same answer from its native cache and from the same native KV tensors after reimport on **38/38** sampled cases. Those checks cover each public task and all five length settings.

## Controlled length sweep

Each length uses the same 48 additional BoolQ questions, balanced by label. The sender keeps the full relevant passage and adds unrelated BoolQ text. Across the 48 items, 16 put the passage early, 16 in the middle and 16 late. An item's position band stays fixed as the distractors grow. Actual Qwen lengths lie within 16 tokens of the labeled target.

| Nominal tokens | Native 8B | Mapped 14B | Native 14B | Question only |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 89.6 | 77.1 | 91.7 | 79.2 |
| 512 | 91.7 | 77.1 | 91.7 | 79.2 |
| 1,024 | 89.6 | 75.0 | 91.7 | 79.2 |
| 2,048 | 87.5 | 43.8 | 91.7 | 79.2 |
| 4,096 | 87.5 | 0.0 | 91.7 | 79.2 |

### Free generation and restricted label selection

| Qwen tokens | Mapped free accuracy | Mapped yes/no ranking | Free answers starting with yes/no |
| ---: | ---: | ---: | ---: |
| 256 | 77.1 | 77.1 | 48/48 |
| 512 | 77.1 | 79.2 | 48/48 |
| 1,024 | 75.0 | 68.8 | 48/48 |
| 2,048 | 43.8 | 54.2 | 40/48 |
| 4,096 | 0.0 | 60.4 | 0/48 |

![Free answers, legal-label accuracy and format compliance](figures/label-ranking.png)

From 256 to 4,096 tokens, mapped accuracy changed by -77.1 percentage points on the same questions (95% paired interval -87.5 to -64.6).

![Matched accuracy by context length](figures/context-quality.png)

## Warm first-token latency

The timer starts with a document and question in host memory and ends after greedy first-token selection on one NVIDIA H100 80GB HBM3. Both frozen models and all adapter tensors are resident. Native processes header, document and question in one forward. Transfer tokenizes the input, runs source prefill, maps the cache, imports it and processes the question. CUDA synchronization brackets each measurement. Source and target run serially on one device. Disk serialization, network transport, model loading and queueing are excluded.

| Qwen tokens | Native 8B p50 | Mapped 14B p50 [IQR] | Native 14B p50 [IQR] | Native / mapped, median paired ratio |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 49.2 | 83.9 [82.8, 112.0] | 28.8 [28.4, 57.8] | 0.35× |
| 512 | 52.8 | 90.3 [82.4, 102.9] | 40.1 [38.1, 67.2] | 0.56× |
| 1,024 | 67.0 | 114.8 [113.4, 143.1] | 69.4 [66.3, 95.3] | 0.63× |
| 2,048 | 99.7 | 170.6 [168.8, 198.7] | 122.8 [120.9, 150.9] | 0.73× |
| 4,096 | 167.8 | 301.7 [287.5, 317.1] | 249.0 [235.5, 263.0] | 0.83× |

Times are milliseconds. Two additional warmup prompts per length are excluded. The 16 measured documents are paired across arms and lengths. Each document uses a shuffled arm order. A ratio above 1 means transfer was faster. These are measurements of the eager PyTorch implementation at batch one.

![Measured first-token latency](figures/first-token-latency.png)

Environment: Python 3.12.16, PyTorch 2.11.0+cu130, Transformers 5.23.0, CUDA 13.0, driver 580.105.08. [Run configuration](evidence/public-bench/config.json) · [Dataset sources](DATA_LICENSE.md) · [OneTriangle’s benchmark framing](https://onetriangle.ai/blog/cache-transfer)
