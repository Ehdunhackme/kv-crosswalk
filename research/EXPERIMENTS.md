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

The completed forward control kept QA F1 at 81.4 in all four settings. Full-pass source prefill with `high` precision changed one choice answer, lowering accuracy from 78.1% to 75.0% on 32 cases. It is not numerically identical. In the four-document timing probe, median full-request transfer time fell from 414 to 333 ms at 4k and from 1,642 to 1,151 ms at 16k. Native receiver medians were 263 and 1,093 ms in the faster run. This is an implementation improvement, but total transfer still lost to native prefill. Cached-source handoff medians were 143 and 476 ms; those exclude source prefill and network transport.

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

The 128-update identity/overlap fit completed. On the same first 32 natural-development questions, QA F1 rose from 54.0 after ridge fitting to 56.9 after distillation, and choice accuracy rose from 62.5% to 68.8%. Its copying check completed all 96 outputs: transfer solved 0/32 UUID questions, versus 32/32 for each native model at the original 128-token limit. Seventeen transferred generations hit that limit, so the expanded-budget check remains necessary. Its smaller optimization budget prevents a clean comparison against the 384-update plain adapter.

Three matched pilots completed 128 calibration documents and 128 updates, replacing one of four training examples with a generated copying task. They compare ordinary grouped features, joint source K/V features, and overlap features with receiver token identity. The joint variant gives each output stream both source keys and values. It increases parameter count and is motivated by the public implementation references in [ENGINEERING_REFERENCES.md](ENGINEERING_REFERENCES.md).

| Forward pilot | Single UUID, /16 | UUID-key lookup, /16 | Short-QA F1, 16 questions | Long-choice accuracy, 16 questions | Best mixed development KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate K/V, three source layers | 10 | 0 | 54.95 | 62.5% | 0.3529 |
| Separate K/V, six source layers | 11 | 8 | 70.16 | 68.75% | 0.2696 |
| Joint K/V, three source layers | 13 | 10 | 64.63 | 75.0% | 0.2919 |
| Token identity with overlap | 12 | 1 | 58.56 | 62.5% | 0.2726 |
| Native Qwen | 16 | 16 | 83.11 | 81.25% | n/a |

These are the same private questions and original 128-token generation allowance. Each natural task covers 12 articles. Every pilot has all 96 synthetic outputs, including both native controls. Mixed KL includes copying cases and cannot be compared directly with the earlier natural-only KL. The identity variant has the lowest KL but weaker generated answers than the joint variant, so KL alone does not rank downstream performance reliably.

The six-source-layer control matches the joint variant's contextual input width, dense map size and residual parameter count. It recovered 19/32 UUID answers and exceeded joint K/V on short QA, while joint K/V reached 23/32 and led on long choice. Their paired UUID-key difference was 12.5 points with a 95% case-bootstrap interval of -12.5 to 37.5. This small pilot does not isolate a decisive advantage of joint inputs over additional source layers. All 96 synthetic outputs and the natural-answer checks completed for this control.

The joint candidate is being extended to 768 updates in both directions, with all 224 synthetic development questions evaluated at the fixed 512-token allowance. The forward extension retains its first 128 updates and optimizer state; live logs confirmed it resumed at update 129. A broader natural-development manifest contains 256 SQuAD questions across all 41 private articles and all 56 private QuALITY questions across 14 articles. It overlaps the earlier private checks and is for method selection, not a new independent test set.

An oracle development diagnostic replaces all mapped keys, or all mapped values, with native receiver states. It needs full receiver prefill and therefore cannot demonstrate a deployable speedup. Its purpose is to determine which part of the cache destroys exact retrieval before adding further model capacity.

The forward oracle completed 16 single-UUID cases: mapped cache 0/16, native keys with mapped values 8/16, mapped keys with native values 0/16, and fully native cache 16/16. The reverse results are respectively 0/16, 2/16, 0/16 and 16/16. Correcting keys helps in both directions but does not recover native performance. This motivates direct attention supervision or additional exact receiver computation; it does not prove that all remaining errors reside in values.

A separate forward repair experiment computed the first 1, 4, 8 or 16 receiver layers over every document token. All four depths produced cache layers bitwise equal to full native prefill, but all four scored 0/16 single-UUID answers at the original 128-token allowance. This repair is not promoted. Unlike arbitrary oracle layer swaps, it executes the upstream computation required for the repaired states; its negative result is retained.

The reverse 64-question repair check also found no improvement: plain transfer scored 64.07 QA F1 and 56.25% choice accuracy; first-layer replacement scored 63.41 and 56.25%; sink/tail repair scored 59.59 and 56.25%; combining them scored 59.94 and 56.25%. Native Ministral scored 62.50 and 78.125%. These exploratory estimates do not support a general QA advantage over native inference.

The 16k training-text profiler attributed about 208 ms of device work to document-wide cumulative sums used by group pooling. An isolated backend computes the same group averages directly with segmented reductions. CPU checks cover differing boundaries, byte-fallback multiplicity, 22k single-token groups and joint-K/V feature order. Equivalent real-number formulas do not imply bit-identical floating-point outputs.

The first completed forward control used the earlier separate-K/V adapter. On 64 private natural questions, segment pooling preserved QA F1 at 81.40 and changed one choice answer, raising accuracy from 75.0% to 78.125%. Next-token argmax agreed on the longest document in each public task; the logits were not bitwise equal. Four measured documents per length, after warmup, gave these median milliseconds:

| Length | Cumulative-sum total | Segment total | Native receiver in segment trial | Segment cached-source handoff |
| --- | ---: | ---: | ---: | ---: |
| 4k | 305.6 | 251.2 | 251.4 | 90.3 |
| 16k | 1,139.1 | 939.8 | 1,088.1 | 266.1 |

At 16k the segment mapping component fell from 424.3 to 209.3 ms. This small diagnostic is the first fresh-request result below native prefill for this implementation, not a final speed claim. Both models remain resident and network transport is excluded. The joint adapter and reverse direction need their own controls before using this backend for final quality and timing.

## Portable execution

Both sender/receiver process controls passed. Each sender process loaded only its source model; a separate receiver process loaded only its target model and matched the two-model reference cache bitwise. Both directions answered their example correctly. Forward, the receiver processed the 39-token question suffix followed by single-token decoding, without prefilling the 101-token transferred document cache. Reverse, those lengths were 28 and 108. This validates the process boundary on one example per direction, not broad answer quality or a network speedup.

## Described-method reference

`described-reference-01` implements the public uncentered ridge equation with fixed regularizer 0.01 and zero bias, then rank-16 continuation distillation with eight documents per update. The default 384 updates see the same number of training examples as the joint candidate's 768 four-document updates. Its objective uses natural document continuations only, without answer labels or the generated-copy curriculum. FP64 calibration statistics and solve stabilize the absolute regularizer; exported maps are FP32. Two numerical tests compare against augmented least squares and verify rank-deficient large-scale inputs.

This is an independent adaptation, not OneTriangle's weights or serving system. Shared-boundary alignment, pre-normalization capture, three depth-nearest layers, calibration data, learning rate and warmup length are explicit project choices. The reference specification records these choices and its source hashes. Native sink/tail repair remains a separately charged inference option. A favorable result against this reference would not establish superiority to the company's unpublished implementation.

### How much does a native tail help?

OneTriangle [describes](https://onetriangle.ai/blog/cache-transfer) computing the first context token and a configurable tail on the larger model. We chose 128 tail tokens as a sensitivity test. This is a project setting. The receiver does the work in either direction, even when it is the smaller model.

Run `bin/research-v2 repair_reference --direction forward` and repeat with `reverse` after exporting the described reference. The receiver computes the first document token with its own header, then recomputes up to 128 nonoverlapping final tokens against the earlier cache. This requires access to the document tokens. Documents of at most 129 tokens receive a fully native document cache. The report counts these cases and the native share of document tokens by task.

Repeat both directions with `--run joint-copy-768` to measure the same intervention on the candidate. The diagnostic uses direct group means, the 312 natural and 224 generated development questions, and paired timings with repair turned on and off. Each of four tasks has two warmups followed by eight measured pairs. Both arms pay for source prefill and translation. The cached-source path omits the former. This diagnostic is separate from the primary public comparison, where both maps run without repair.

The 129-token cutoff covers 83 of 312 natural development questions with Qwen as receiver and 81 with Ministral. None of the 224 synthetic development questions fall below this cutoff. Separate fully recomputed and partially transferred examples when interpreting a gain.

### Results with repair

All four runs finished with 536 questions each. The joint and separate recipes used the same direct pooling backend and repair budget. The table reports joint minus separate in score points. Intervals use 3,000 paired article resamples, with each question weighted equally. Both methods used one training seed.

| Direction | SQuAD F1, joint / separate | Difference and 95% interval | Difference on documents over 129 tokens | QuALITY accuracy, joint / separate |
| --- | ---: | ---: | ---: | ---: |
| Ministral → Qwen | 77.0 / 74.3 | +2.6 [0.4, 5.0] | +3.9 [0.7, 7.2] | 71.4 / 71.4 |
| Qwen → Ministral | 65.2 / 60.9 | +4.3 [2.1, 7.0] | +6.4 [3.1, 9.8] | 58.9 / 58.9 |

Each direction has 256 SQuAD questions from 41 articles and 56 QuALITY questions from 14 stories. The longer SQuAD subset includes 173 forward and 175 reverse questions. QuALITY's paired intervals span −10.7 to 8.9 and −7.1 to 7.1 points. A tie on this sample leaves substantial uncertainty.

Across four UUID conditions the strict identifier check found 45 versus 0 correct forward answers and 29 versus 1 in reverse, out of 64 per direction. Both recipes failed all 16 reverse multi-key questions at 16k. On the 4k common-word task in reverse, the joint recipe scored 45.0 against 79.4 for separate mapping. Generation limits affected 34 joint and 33 separate outputs forward, and 38 joint and 101 separate outputs in reverse. Every output was scored.

Median first-token latency at 16k with repair was 1,096 ms joint versus 1,037 ms separate forward and 1,444 versus 1,403 ms in reverse. Each figure uses eight measured single-UUID requests after two warmups, including the sender, mapping, repair and receiver question. These small probes ran in separate sessions on one GPU. They exclude transport. The [complete table](../figures/research-v2/paired-repair.json) reports each task, cutoff counts, scores without fully recomputed documents, paired gaps, and the timings with and without repair. Rebuild it with `python -m research.repair_report`.

## Follow-up on matching one identifier to another

The forward joint fit completed 768 updates. Summing the per-update timers gives 2,255 seconds, or 37.6 minutes on one H100. This excludes calibration, model loading, validation, checkpointing, restarts and evaluation. The lowest mixed development KL was 0.1491 at update 704, compared with 0.4243 before the updates and 0.1548 at the end.

At the 512-token generation allowance, the selected forward map recovered 13/16 single UUIDs at each of 4k and 16k. Multi-key UUID retrieval fell from 13/16 to 5/16. The number of distinct UUIDs in the latter documents increased from 100 to 424, so length and interference vary together. Among the 11 failed 16k multi-key answers, four contained no complete UUID after removing the query key, two contained a different ID from the document and five contained a complete ID absent from the document. These counts describe outputs and cannot identify which attention heads caused the errors.

The reverse fit selected update 768. Its mixed development KL fell from 0.6208 to 0.1486. The recorded updates took 2,014 seconds on the H100, with the same exclusions as forward. The receiver found 13/16 single UUIDs at both lengths, 3/16 multi-key UUIDs at 4k and 0/16 at 16k. On the first 16 natural questions per task the reverse adapter scored 62.2 F1 for short answers and 62.5% accuracy for long multiple choice. Native Ministral scored 52.0 F1 and 68.8% respectively. The [joint fit comparison](../figures/research-v2/joint-copy-768-private-forward-reverse.pdf) covers every synthetic development question in both directions.

The `binding-192` experiment starts from each direction's selected joint map. Each update uses two generated UUID-to-UUID documents with independently sampled identifiers, one natural question and one natural continuation. Document lengths target 1,024 to 8,192 receiver tokens. Two layouts and three question wordings vary across examples. Queries sample all thirds of the document. The low-rank update uses rank 16 with a peak learning rate of 0.000007. Both base models stay frozen.

Run `python -m research.binding_study --direction forward` and repeat with `reverse` in the project environment. The driver waits for the parent controls and measures paired differences from the parent on all 224 synthetic and 312 natural development questions. Its checkpoint selection uses a separate loss set. These results are exploratory because development errors motivated the intervention. The two-method public study stays fixed regardless of this outcome.

Both follow-up fits finished. At 4k, multi-key retrieval rose from 13/16 to 16/16 forward and 3/16 to 5/16 in reverse. At 16k it rose from 5/16 to 6/16 forward and stayed at 0/16 in reverse. Short-answer F1 fell from 76.2 to 74.7 forward, with a paired article interval of −3.0 to −0.2 points. It stayed at 64.2 in reverse. QuALITY accuracy was unchanged in both directions. The specialist fit has no clear general advantage.

## Local repair after the question arrives

The joint map still builds its cache before seeing the question. Once the question arrives, the receiver looks for the longest term of at least six characters that occurs exactly once in the document. The matcher keeps hyphenated terms intact and ignores case. With no anchor or a document of at most 128 receiver tokens, it leaves the cache unchanged.

For a match the receiver uses its tokenizer to locate a 128-token window starting roughly 32 tokens before the match. It runs just that window against the translated prefix and overwrites the keys and values at their original positions. Later positions retain their translated states. The question and the generated answer format stay unchanged. This is a query-dependent hybrid with access to the document text. The window can contain the answer. The experiment tests whether local rereading helps, without isolating how much the remainder of the translated cache contributes.

The quick run uses the same joint checkpoint, segmented pooling, greedy decoding and 128-token output allowance in both arms. It orders the public cases within each task by SHA-256 of a fixed salt, task and case ID, then takes 8 multi-key UUID questions at 16k, 4 at 4k, 4 multi-key number questions at 16k, and 8 HotpotQA questions. Each direction gets the same texts. This sample is separate from the earlier private questions. The output allowance differs from the 512-token private study. Numerical comparisons use only the paired quick run.

The identifier metric requires exactly the requested complete IDs after ignoring repeated query keys. HotpotQA uses answer F1. The incremental time includes anchor search, tokenization, receiver prefill and the cache update. It excludes the shared map and decoding. Each arm gets its own decode. Only the experimental arm changes the prefix, after baseline generation. A serving implementation would need a request-local cache or copy-on-write.

With the fitted adapters, benchmark manifests and environment from the [reproduction guide](../REPRODUCE.md), use the following commands from the project root.

```bash
source env.sh
export PYTHONPATH="$PWD/.cache/bench-tools:${PYTHONPATH:-}"
flock .cache/experiment.lock .venv/bin/python -m research.quick
.venv/bin/python -m research.quick_report
.venv/bin/python -m research.plot_quick
```

## Original full evaluation plan (paused)

Before fitting finished, we checked the complete retrieval manifest for answer placement. Of 3,072 retrieval questions, 782 have a single answer in the first third of the document, 796 in the middle and 726 in the final third. The other 768 require multiple answers. All requested answer markers occurred exactly once per corresponding document. The split uses UTF-8 byte position and keeps every case.

An additional identifier-set check rejects answers that include unrelated complete IDs. It preserved the four forward pilot totals of 10, 19, 23 and 13 out of 32 in table order. It does not require an answer to consist solely of the ID. The primary benchmark still uses the RULER string metric.

- Finish all 12,961 questions in the four declared public splits, including long Qasper documents and Unicode cases.
- Finish the predefined 4,992 RULER questions: all 13 task configurations, 128 examples each at 4k, 8k and 16k, in both directions.
- Keep native sender, native receiver and question-only controls. Reuse native outputs only under an identical inference protocol.
- Preserve failed cases and length-terminated generations. Reports recompute scores and final plots refuse incomplete runs.
- Use a matched described-method baseline before making a claim against OneTriangle. Its published models and serving system differ from this experiment.
- Report the training seed limitation, document-cluster confidence intervals, full-request latency, cached-source handoff latency, mapping cost and payload size.
