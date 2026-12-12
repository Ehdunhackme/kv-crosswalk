# Improving cross-tokenizer KV transfer

Can a receiver recover the right fact from a translated cache when two IDs differ by one letter? We tested three changes against the original key-corrected mapper. Forward is Ministral 3 8B to Qwen3 14B. Reverse uses the opposite direction. Each direction has its own adapter.

## Training against the receiver's answers

Starting from the shipped mapper, we trained a rank-16 update using 256 synthetic manifests and 128 SQuAD training questions. The loss rewarded generating each answer and stopping at the right point, with a second term matching predictions from native receiver prefill. Both language models and the token-alignment gate stayed frozen. At export the update folds into the original projection, so the weight dimensions and receiver packet format stay the same.

Every test ID was absent from both the original calibration and the 384 answer-training examples. Both 64-case sets ask for North. The 32-case set asks for the other depot whose ID differs by one letter. Every layout includes two versions that exchange the two IDs. Each cell marked exact counts a success only when the receiver generated the requested ID by itself, with no extra words.

| Direction and set | Shipped exact | Tuned exact | Native exact | Right ID first, shipped → tuned | Both swaps correct, shipped → tuned | Paired exact gain in points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward, first | 26/64 | 53/64 | 64/64 | 35 → 53 | 9 → 24 of 32 | +42.2 (+26.6, +57.8) |
| Forward, repeat | 29/64 | 54/64 | 64/64 | 37 → 54 | 11 → 25 of 32 | +39.1 (+20.3, +57.8) |
| Forward, other depot | 17/32 | 32/32 | 32/32 | 21 → 32 | 8 → 16 of 16 | +46.9 (+21.9, +71.9) |
| Reverse, first | 6/64 | 62/64 | 64/64 | 34 → 62 | 2 → 30 of 32 | +87.5 (+78.1, +96.9) |
| Reverse, repeat | 3/64 | 62/64 | 64/64 | 41 → 62 | 0 → 31 of 32 | +92.2 (+84.4, +98.4) |
| Reverse, other depot | 3/32 | 30/32 | 32/32 | 18 → 30 | 1 → 14 of 16 | +84.4 (+65.6, +96.9) |

Token boundaries differ inside the requested ID in half the North-depot prompts. The counts below pool the first and repeat sets. Both groups still require cross-family cache translation.

| Direction | Same boundaries, shipped → tuned | Different boundaries, shipped → tuned |
| --- | ---: | ---: |
| Forward | 38/64 → 58/64 | 17/64 → 49/64 |
| Reverse | 5/64 → 61/64 | 4/64 → 63/64 |

### What did the tuned receiver get wrong?

For each unsuccessful North-depot prompt, we classified the first ID-shaped string in the generated answer. An invented ID has the expected format but appears nowhere in the document.

| Direction | Misses out of 128 | Right ID with extra text | One-letter decoy | Other depot ID | Invented ID | No ID found |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward | 21 | 0 | 2 | 0 | 18 | 1 |
| Reverse | 4 | 0 | 1 | 1 | 2 | 0 |

Forward case `replication-001-aligned-0` expected `ZEW-LBG-64` and produced `ZEW-LBW-64`. Reverse case `replication-011-aligned-0` expected `FCZ-ZUD-91` and produced `FCZ-EVJ-91`.

## Passage questions

Token F1 measures overlap with reference answers (0–100). The first set repeats 20 development questions from the earlier calibration comparison. The fresh set uses different paragraphs and questions from those same 20 articles. Both sets exclude training passages. Each row compares the same prompts with identical decoding.

| Direction and question set | Shipped F1 | Tuned F1 | Native F1 | Tuned exact answers | Paired F1 gain (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward, repeated | 28.2 | 74.1 | 84.5 | 11/20 | +45.9 (+21.6, +69.0) |
| Forward, fresh | 31.2 | 64.5 | 88.6 | 8/20 | +33.3 (+6.5, +57.6) |
| Reverse, repeated | 32.8 | 75.1 | 84.9 | 12/20 | +42.3 (+23.1, +60.7) |
| Reverse, fresh | 27.5 | 87.9 | 90.0 | 17/20 | +60.4 (+40.4, +80.0) |

Intervals are paired percentile bootstraps over independent layouts (16, 16 and 8) or articles (20). They describe prompt sampling with these trained checkpoints. Training-seed variation was not measured.

## What the two earlier experiments changed

The coverage experiment refit the affine mapper with 3,600 distinct training IDs, up from 144. In a separate lexical experiment, a second input exposed first-layer source values directly to each deeper map. The causal version reads the most recently completed source token. The offline version can see the rest of the source token containing a receiver row's last byte. Its results assume the sender has the completed prompt.

| Direction and ID set | Shipped exact | Expanded exact | Causal lexical exact | Offline lexical exact | Native exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward, coverage | 24/64 | 24/64 | — | — | 64/64 |
| Forward, lexical | 26/64 | 30/64 | 29/64 | 32/64 | 64/64 |
| Forward, lexical repeat | 27/64 | 32/64 | 31/64 | 26/64 | 64/64 |
| Reverse, coverage | 3/64 | 3/64 | — | — | 64/64 |
| Reverse, lexical | 2/64 | 2/64 | 29/64 | 27/64 | 64/64 |
| Reverse, lexical repeat | 4/64 | 2/64 | 31/64 | 30/64 | 63/64 |

Each experiment uses its own ID sets. Interpret comparisons within the same row. The answer-fit method starts with the original key-corrected mapper and uses additional labeled examples; this design cannot isolate the contribution of the low-rank parameterization from that of the supervision.

## Where this result applies

The benchmarks cover one model pair, short English passages and one synthetic manifest format. The native column measures the receiver prefilling the original document. The transfer columns use source KV plus span alignment at the sender; the receiver gets a KV packet and a question. Long context, other scripts, a third model family and end-to-end latency remain open measurements.

The training protocols, raw generations, checksums and reproduction commands ship with the source. [Answer-fit protocol](../direct/answer_fit_protocol.md) · [Raw cases](../evidence/answer-fit/) · [Reproduction](../REPRODUCE.md) · [Weights](CHECKPOINTS.md)
