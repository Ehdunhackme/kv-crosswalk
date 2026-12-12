# Near-perfect copying on a held-out ID task

The final Ministral 3 8B → Qwen3 14B adapter missed the predeclared 98% goal for unassisted exact copying. It returned 125/128 and 119/128 correct on the two untouched tests. An observed threshold on finite samples applies to these prompts and checkpoints.

Each prompt includes a competing ID one letter away. We held the prompts, decoding and receiver fixed for all arms. The baseline is the 1,280-update lexical adapter from the previous experiment. The new adapter adds a rank-16 update using examples with both versions of the fact and a penalty for favoring an incorrect answer token. Both language models remain frozen. The receiver sees the translated cache and the question. The list of possible IDs is used only during training or optional sender-side validation.

| Test | Previous lexical | New unassisted | Native prefill | New, both swaps correct | Paired gain, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| First holdout | 122/128 | 125/128 | 128/128 | 61/64 | +2.3 (-0.8, +5.5) |
| Second holdout | 116/128 | 119/128 | 128/128 | 57/64 | +2.3 (-0.8, +5.5) |
| Changed layout and depot | 27/32 | 28/32 | 32/32 | 13/16 | +3.1 (+0.0, +9.4) |

Each main holdout uses 32 independently sampled layouts, each with two tokenizer groups and two swap versions. The changed-format check has eight layouts. Confidence intervals are paired bootstraps over layouts. Single training seed.

| Both main sets combined | Previous lexical | New | Native |
| --- | ---: | ---: | ---: |
| Same ID boundaries | 125/128 | 126/128 | 128/128 |
| Different ID boundaries | 113/128 | 118/128 | 128/128 |

## Natural passages

On 24 fresh passage questions, answer-token F1 was 58.5 for the previous lexical adapter, 80.2 for the refinement and 93.6 for native Qwen (0–100). The new adapter gave 17/24 exact answers. All 24 paragraphs and questions were excluded from earlier evaluations. The same development articles can appear in earlier rounds.

## Optional ID validation at the sender

A sender that retains the document can check whether the returned ID occurs anywhere in it. For an absent ID it can correct a unique one-character neighbor, or ask the receiver to prefill the original document. The second route requires access to the text and was scored by replaying measured native responses. Neither check detects a real ID assigned to the wrong depot. The unassisted results above use neither check.

| Test | New unassisted | Sender spelling repair | Native-on-miss replay | Native retries |
| --- | ---: | ---: | ---: | ---: |
| First | 125/128 | 127/128 | 128/128 | 3/128 |
| Repeat | 119/128 | 123/128 | 128/128 | 9/128 |
| New Format | 28/32 | 30/32 | 31/32 | 3/32 |

The benchmark uses short inputs and IDs of one shape. End-to-end latency, long contexts and other model families were outside this test. The sender assumes a completed prompt because a source token can cross a receiver-token boundary.

## Live conditional routing

With the exported forward weights, we fed a separate run only the documents and questions and performed each native retry on demand. It answered 256/256 main prompts exactly, including 12 native retries. On the changed format it answered 31/32 exactly with 3 retries. A wrong answer that is a real ID can pass the membership check. Both models were resident on one GPU for this verification; serving latency was not measured.

[Raw live outputs](../evidence/contrast/live-routes.jsonl)

[Precision study in both directions](PRECISION.md) · [Final training protocol](../direct/contrast_protocol.md) · [Raw cases and packet check](../evidence/contrast/) · [Reproduce](../REPRODUCE.md)
