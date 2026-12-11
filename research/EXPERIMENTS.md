# Experiment decisions

This record separates development evidence from final benchmark results. It is updated as experiments finish; pending tests do not count as improvements.

## Completed adapter fits

| Run | Calibration / updates | Development observation | Decision |
| --- | --- | --- | --- |
| `group-kl-pilot` | 64 documents / 64 updates, one document per update, learning rate `3e-4` | Forward short-QA F1 fell from 47.4 to 14.1 on 16 cases. Reverse F1 rose from 31.5 to 55.6. | Retain the failed forward run. Test more conservative optimization and key normalization. |
| `prenorm-kl-01` | 128 documents / 384 updates, four documents per update, learning rate `1e-5` | Forward development KL fell from 0.3345 to 0.2077; reverse fell from 0.3206 to 0.1843. | Evaluate generated answers and retrieval separately. Multiple changes distinguish this run from the first pilot, so it does not isolate a normalization effect. |

On the first 32 generated-answer development cases, the revised forward adapter improved short-QA F1 from 51.2 to 74.9 and long-choice accuracy from 62.5% to 68.8%. Reverse short-QA F1 improved from 33.9 to 54.1, while long-choice accuracy stayed at 62.5%. There are only 16 examples per task in this check.

On a separate 64-example development check, the forward adapter reached 81.4 F1 on short QA and 78.1% on long choice, versus native Qwen's 75.7 and 81.3. These 32-example task estimates are too small to establish superiority. Native first-layer replacement did not improve this check. Initial-token plus 128-token tail repair reduced QA F1 to 75.1; combining repair with the first-layer replacement reached 81.3% on long choice. The plain mapper remains the candidate for broad evaluation.

## Execution changes

The first timing probe used four measured documents at each of 4k and 16k receiver tokens, plus warmup. It found that the chunked source prefill and highest-precision FP32 maps cost more than native receiver prefill. Already-prefilled-source handoff was faster. These are diagnostic timings, not final speed claims.

The next control crosses two prefill settings, 1,024-token chunks and one full pass, with PyTorch's `highest` and `high` FP32 matrix-multiplication settings. It compares generated answers on 64 development examples and next-token distributions on the longest document in each public task. The latter test uses documents and prompts to check numerical stability, without selecting parameters from benchmark answer scores. Final quality and latency must use the same selected execution settings.

## Exact-token retrieval

The separate synthetic development set revealed zero exact retrieval on its first completed 4k UUID tasks for the plain mapper. Native controls are evaluated on the same examples. The complete set has a different seed from the final RULER benchmark and excludes its public QA corpora.

The original-budget development run also found a protocol failure: both native models used the 30-token variable-tracing allowance on introductory text and were cut off before their answers. All final RULER arms therefore receive 512 generated tokens. This change was fixed before any full RULER evaluation, preserves the generated questions and references, and retains the original-budget manifest and outputs. It does not explain away the UUID transfer failure: the native models already solved those tasks under the original budget.

Shared-boundary pooling assigns identical unrotated features to multiple receiver tokens in one group. This discards distinctions that ordinary semantic QA may tolerate but exact identifier copying cannot. Two concrete changes test that mechanism:

The token audit limits this explanation: only 2 of the 16 forward single-UUID cases at 4k had a direct different-token collision within the answer's token spans. The multiple-value and multiple-query answer spans had none, despite zero transferred retrieval. Pooling collisions therefore do not explain most failures by themselves. The audit does not rule out errors in other document tokens or in the fitted projections. A copying-curriculum comparator without added token features is needed before attributing improvements to the new alignment.

1. **Byte-overlap alignment:** weight source states by their overlap with each individual receiver token, retaining distinct rows when the spans permit it. The sparse implementation also retains repeated Unicode byte-fallback spans.
2. **Receiver token identity:** append the receiver's local first-layer key and value projections to every layer's mapping input. These depend on each token's embedding, before attention across the document. They give the mapper token-specific information when one source token covers multiple receiver tokens.

The `identity-overlap-pilot` combines these changes in a 128-update development experiment. It has extra parameters and receiver-derived features; it is not a same-capacity ablation. If it improves held-out copying, separate alignment and identity controls are needed to attribute the gain.

Receiver token features are not free or obtainable from a stock sender cache alone. A portable implementation needs a receiver-derived token lookup table, whose storage, lookup time and provenance must be reported. This remains a pair-specific adapter.

A training-only generated-copy curriculum is implemented as a further option, disabled in the initial identity pilot. It generates registries of random codes from its own seed, preserves the queried entry, and varies length and evidence position. It does not read RULER examples. The purpose is to test whether continuation distillation needs explicit copying examples; it must be checked for regressions on natural QA.

## Final evaluation conditions

- Finish all 12,961 questions in the four declared public splits, including long Qasper documents and Unicode cases.
- Finish the predefined 4,992 RULER questions: all 13 task configurations, 128 examples each at 4k, 8k and 16k, in both directions.
- Keep native sender, native receiver and question-only controls. Reuse native outputs only under an identical inference protocol.
- Preserve failed cases and length-terminated generations. Reports recompute scores and final plots refuse incomplete runs.
- Use a matched described-method baseline before making a claim against OneTriangle. Its published models and serving system differ from this experiment.
- Report the training seed limitation, document-cluster confidence intervals, full-request latency, cached-source handoff latency, mapping cost and payload size.
