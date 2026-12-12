# Exact ID copying across tokenizers

We defined near-perfect as at least 126 exact responses on each of two 128-prompt tests (98%). The forward adapter maps Ministral 3 8B to Qwen3 14B. The reverse adapter maps Qwen to Ministral. Each test includes 32 independent layouts, each with two tokenizer groups and both versions of a one-letter ID swap.

| Direction and set | Previous | New | Native | Both swaps correct, new | New minus previous, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward, first | 111/128 | 124/128 | 128/128 | 61/64 | +10.2 (+3.1, +18.0) |
| Forward, repeat | 114/128 | 122/128 | 128/128 | 59/64 | +6.2 (+0.0, +14.8) |
| Forward, new format | 25/32 | 25/32 | 32/32 | 11/16 | +0.0 (-9.4, +9.4) |
| Reverse, first | 125/128 | 124/128 | 128/128 | 61/64 | -0.8 (-3.9, +1.6) |
| Reverse, repeat | 125/128 | 128/128 | 128/128 | 64/64 | +2.3 (+0.0, +5.5) |
| Reverse, new format | 26/32 | 27/32 | 32/32 | 12/16 | +3.1 (-15.6, +15.6) |

The new-format prompts change both the record layout and the requested depot. Score changes there can reflect either. Intervals use a paired bootstrap over layouts or articles, keeping all versions of a layout together. Only one training seed was tested.

## Where tokenization differed

| Direction | Same ID boundaries, previous → new | Different ID boundaries, previous → new |
| --- | ---: | ---: |
| Forward | 120/128 → 125/128 | 105/128 → 121/128 |
| Reverse | 126/128 → 126/128 | 124/128 → 126/128 |

## Unseen passage questions

Answer token F1 ranges from 0 to 100. Each of the 24 questions comes from a different SQuAD development article and a previously unused paragraph.

| Direction | Previous F1 | New F1 | Native F1 | New exact |
| --- | ---: | ---: | ---: | ---: |
| Forward | 62.2 | 76.2 | 83.6 | 17/24 |
| Reverse | 88.3 | 90.5 | 81.5 | 18/24 |

## Sender-side checks on the 256 primary ID prompts

The sender can compare the output with the unordered set of IDs in its document. One option repairs a uniquely identifiable one-character error and otherwise keeps the output. Another accepts any exact ID in the document and reruns native prefill for the rest. The latter numbers replay each case's separately measured native answer; latency was not measured. Either policy can accept a different depot's real ID. Open-ended passage answers use neither policy.

| Direction and adapter | Unassisted | Sender spelling repair | Native fallback replay | Requests routed to native |
| --- | ---: | ---: | ---: | ---: |
| Forward, previous | 225/256 | 234/256 | 250/256 | 25/256 |
| Forward, tuned | 246/256 | 246/256 | 253/256 | 7/256 |
| Reverse, previous | 250/256 | 253/256 | 255/256 | 5/256 |
| Reverse, tuned | 252/256 | 253/256 | 256/256 | 4/256 |

## What changed

The new adapter reads each deeper source stream plus the first-layer value of the source token covering the receiver token's final byte. It uses the completed source prompt and doubles the input width of its projection. We trained a rank-16 update on 1,024 synthetic manifests and 256 labeled passage questions. Both base models stayed frozen. The test compares the complete change against the earlier 384-update adapter, so it does not identify which part caused the gain. The receiver receives only the translated KV packet and the question on the ordinary transfer path.

The data cover short English passages, one model pair, and a structured ID format. The exported tables support up to 4,096 receiver document tokens; the study did not establish accuracy at that length.

[Fixed experiment protocol](../direct/precision_protocol.md) · [Case-level answers](../evidence/precision/) · [Reproduction](../REPRODUCE.md)
