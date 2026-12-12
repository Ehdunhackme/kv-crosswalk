# Bidirectional cache-transfer study

This study evaluates **Ministral 3 8B → Qwen3 14B** and **Qwen3 14B → Ministral 3 8B** with separate adapters. The base models stay frozen. The mapper learns from SQuAD and QuALITY training documents, with article-level development separation.

[35-paper literature review](LITERATURE.md) · [Experiment decisions](EXPERIMENTS.md) · [Method and information boundaries](METHOD.md) · [Fixed protocol](protocol.md) · [Source manifest](sources.json)

For the 16k alignment experiment, see [soft attention and adaptive repair](SOFT.md). It includes the training commands, a four-way comparison and GPU timings.

## What survives transfer?

![On 224 forward development questions, the transferred receiver performs best on multi-query retrieval. Tracing variables and counting words remain difficult.](../figures/research-v2/joint-copy-768-private-forward.png)

All 672 answers were scored. Each row at each nominal length covers 16 private questions with 512 generated tokens allowed per answer. Dots show the mean RULER score and lines give 95% percentile intervals from 3,000 whole-document resamples. Identical scores across all 16 questions produce zero-width intervals. These intervals describe one fitted adapter and do not cover retraining variability.

On 16k multiple-value questions the receiver recovered 89.1% of the requested values on average, but returned the full set on only 10/16 questions. Variable tracing dropped to 21.3% against native Qwen's 87.5%. Across both lengths, 31 transferred answers reached the token limit, versus two for Qwen and one for Ministral. They all remain in the scores.

The first 16 short-answer development questions yielded 82.0 F1 after transfer and 83.1 with native Qwen. On the first 16 long-choice questions the corresponding accuracies were 75.0% and 81.3%. The small samples and the retrieval failures limit what these QA results tell us.

[Vector plot](../figures/research-v2/joint-copy-768-private-forward.pdf) · [Scores, strict checks and intervals](../figures/research-v2/joint-copy-768-private-forward.json)

## Where does retrieval break?

![Each symbol represents a generated answer. The forward model solved thirteen of sixteen single-ID questions at both lengths, but only five of sixteen long multi-key questions.](../figures/research-v2/joint-forward-uuid-errors.png)

The selected 768-update fit maps Ministral to Qwen. Each row shows all 16 private questions in that condition, ordered by case number. Rows use independently generated documents. An ID here is a UUID, a string of 32 hexadecimal digits and four hyphens. The check ignores a repeated question key, accepts explanatory text and rejects additional complete IDs. The standard string score produced identical totals. The nominal length labels refer to the generator settings. These small sets motivated the [binding experiment](EXPERIMENTS.md#follow-up-on-matching-one-identifier-to-another).

[Vector plot](../figures/research-v2/joint-forward-uuid-errors.pdf) · [Case labels, intervals and hashes](../figures/research-v2/joint-forward-uuid-errors-provenance.json)

## What changed

The old adapter handled short IDs but lost most of its accuracy on long documents. The new experiments use complete shared-boundary token groups, three source layers per receiver layer, receiver-native chat headers, and continuation distillation. A second run maps keys before key normalization, uses four documents per optimizer update, and compares every selected checkpoint with the initial ridge map.

For a source that normalizes keys, the pre-normalization method captures extra key states during source prefill. In the reverse direction this requires Qwen prefill hooks and additional cache memory. A stock Qwen KV cache does not retain those magnitudes. The handoff timing therefore assumes these source states were retained, and records their bytes separately. The post-normalization pilot uses the ordinary stored cache.

The first post-normalization pilot is retained as a failed forward experiment: on 16 private SQuAD development examples, answer F1 fell from 47.4 to 14.1 after training. Its reverse-direction F1 rose from 31.5 to 55.6 on the same questions. These are exploratory development scores, not public benchmark estimates. They motivated the normalization and optimization changes; they do not establish a general improvement.

![Development continuation KL decreases during adapter training in both directions.](../figures/research-v2/development-kl.png)

Mean continuation KL on 32 fixed development cases. Lower is closer to the native receiver's predictions. One training seed is shown; generated answers and exact retrieval are evaluated separately. [Vector PDF](../figures/research-v2/development-kl.pdf) · [Data provenance](../figures/research-v2/training-provenance.json)

## Copying improves with joint key/value features

The joint 128-update forward pilot solved 23 of 32 UUID retrieval questions, versus 10 for the three-layer separate-K/V map and 13 for receiver token-identity features. Joint features let each receiver key or value map read both source streams. They double the contextual feature width. A six-layer separate-K/V control with matching parameter count recovered 19/32 and scored higher on short QA; joint K/V led on long-choice questions. These small checks show a trade-off, not a decisive winner.

![Forward pilots, including a matched-capacity control, with uncertainty intervals on exact copying and natural questions.](../figures/research-v2/copy-pilot-capacity.png)

Private development, one training seed, 128 calibration documents and 128 updates. Each task has 16 questions. Copying uses 95% Wilson intervals; natural tasks use whole-article bootstrap intervals across 12 articles per task. All arms use the original 128-token generation allowance. The joint candidate is being tested at 768 updates in both directions, with broader natural questions and the expanded synthetic protocol. These are not final benchmark scores. [Vector PDF](../figures/research-v2/copy-pilot-capacity.pdf) · [Data provenance](../figures/research-v2/copy-pilot-capacity-provenance.json)

## Where the earlier mapper loses exact strings

The earlier 384-update mapper, trained without the copying curriculum, fails this private UUID check. Replacing its keys with native receiver keys restores 8 of 16 single-needle answers forward and 2 of 16 in reverse; replacing only its values restores none. Both native components solve all 16 in each direction. This implicates key errors, but also shows that correcting keys alone does not recover native performance.

![Layerwise cache error and exact retrieval under native-key or native-value substitutions in both directions.](../figures/research-v2/copy-diagnostic-forward-reverse.png)

These are 16 private-development examples at roughly 4k Qwen tokens, with a 128-token generation allowance. Cache curves show relative reconstruction error with 95% case-bootstrap intervals; retrieval estimates use 95% Wilson intervals. The unswapped component remains mapped. Every native substitution uses full receiver prefill, so this is a mechanism diagnostic, not an efficient repair method. [Vector PDF](../figures/research-v2/copy-diagnostic-forward-reverse.pdf) · [Data provenance](../figures/research-v2/copy-diagnostic-forward-reverse-provenance.json)

## Coverage

| Evaluation split | Questions | Longest document, either tokenizer |
| --- | ---: | ---: |
| BoolQ validation | 3,270 | 1,266 tokens |
| HotpotQA distractor validation | 7,405 | 3,584 tokens |
| QuALITY development | 2,086 | 8,466 tokens |
| LongBench Qasper test | 200 | 22,029 tokens |

The manifest includes **all 12,961 questions** across 10,606 documents. Unicode byte-fallback tokens retain their overlapping spans. Rotary positions are computed from the receiver configuration, removing the old export's 4,096-token table limit. Native cache reimport produced identical next-token logits on the longest document in each task, in both directions. Preparing the complete manifest does not mean model evaluation has finished.

The full-document audit found zero duplicates across fitting, development and evaluation after Unicode normalization, case folding and whitespace normalization. A stricter passage scan found 34 evaluation documents sharing at least 32 normalized words with fitting or development data. Five QuALITY documents matched publisher/transcriber notices. The complete benchmark retains every question, and the subgroup report also separates examples without these phrase matches. Neither audit covers paraphrases or base-model pretraining.

## Work record

- [x] Review 35 relevant papers and accessible OpenReview discussions for three direct transfer studies and five supporting papers.
- [x] Replace the original figures with paper-sized PDF, SVG and PNG exports.
- [x] Preserve and audit the original results, including the failures.
- [x] Enumerate all four public splits without the old length or offset exclusions.
- [x] Validate native cache reimport through approximately 22,000 tokens in both directions.
- [x] Fit and evaluate an initial bidirectional pilot on private development data.
- [x] Finish the pre-normalization training runs and check generated answers.
- [x] Compare native first-layer information and sink/tail repair on development examples.
- [x] Compare three copying-curriculum pilots at the same calibration and update budget.
- [x] Finish the matched-capacity control.
- [ ] Finish the longer joint-K/V fits and broader development checks.
- [ ] Validate sender-only portable exports and mapping optimizations.
- [ ] Finish every primary benchmark case in both directions.
- [ ] Run RULER across its 13 task configurations at 4k, 8k and 16k.
- [ ] Measure full request latency and already-prefilled-source handoff latency.
- [ ] Publish audited bidirectional figures and revise the main results.

## Run the experiments

Use the project environment from the root repository. GPU commands share the existing experiment lock. Dataset and model preparation are described in [REPRODUCE.md](../REPRODUCE.md).

```bash
source env.sh
export PYTHONPATH="$PWD/.cache/bench-tools:${PYTHONPATH:-}"
python -m research.coverage
python -m research.training_data
python -m research.audit_data

for direction in forward reverse; do
  bin/research-v2 train --direction "$direction" --run prenorm-kl-01 \
    --steps 384 --calibration 128 --learning-rate 0.00001 --accumulate 4
  bin/research-v2 development --direction "$direction" --run prenorm-kl-01
done
```

Training saves an initial ridge checkpoint, the checkpoint selected by development KL, per-document training losses, development losses and optimizer state. It refuses to resume if its configuration, training data or training source files change. An unchanged initial ridge map can win selection.

The completed `prenorm-kl-01` fits used the training code in commit `c0c92c1`; their saved source hashes match that revision. Later commits add experiment options. Use the recorded revision when resuming an existing fit, or a new run name for a changed experiment.

The full evaluator defaults to all questions and four arms: transfer, native receiver, native sender and question-only receiver. Each result has a stable case identifier, document hash, output, score and completion status. Errors remain visible and are retried on resume. Native outputs can be reused in the opposite direction only when the data, generation settings and inference code match.

```bash
bin/research-v2 evaluate --direction forward \
  --adapter results/research-v2/prenorm-kl-01/forward/best.safetensors \
  --out results/research-v2/full-forward --matmul-precision high --source-chunk 0
bin/research-v2 evaluate --direction reverse \
  --adapter results/research-v2/prenorm-kl-01/reverse/best.safetensors \
  --out results/research-v2/full-reverse \
  --reuse-native results/research-v2/full-forward --matmul-precision high --source-chunk 0
python -m research.report --forward results/research-v2/full-forward \
  --reverse results/research-v2/full-reverse --out results/research-v2/full-summary.json
python -m research.plot_full --summary results/research-v2/full-summary.json
```

The report recomputes scores from saved generations and checks every expected case. Final plotting refuses incomplete results. Quality intervals resample whole documents, retaining correlations among questions about one story or paper.

For long evaluations sharing one GPU with experiments, `python -m research.worker` accepts the evaluator's arguments and resumes 600-second slices. It releases the experiment lock between slices and keeps every completed case. A slice ending is not benchmark completion; only a complete coverage audit establishes that.

## Comparison with OneTriangle

The OneTriangle post uses different model pairs and serving conditions. Its published numbers cannot serve as a direct baseline for this pair. A stronger result requires a matched comparison with its described mapping and repair method, including source prefill, alignment, mapping, receiver work and uncertainty. Reverse transfer is particularly relevant when the larger source model has already processed the context; a fresh larger-model prefill has its own cost.

RULER uses the pinned NVIDIA generators with 128 examples per task/length, shared Qwen-sized text across directions, and official string-match metrics. The project separates the final question from the cached prefix and uses the models' chat templates, so these results must be labeled as this protocol rather than a reproduced RULER leaderboard score. The raw generated examples and corpus hashes are retained locally for exact reruns.

The final chat-protocol RULER runs allow **512 generated tokens for every arm**. The original 30-token variable-tracing budget cut both native models off during their answer introductions in the separate development run. `python -m research.ruler_budget --source .cache/research-v2/ruler/manifest.jsonl --out .cache/research-v2/ruler/manifest.jsonl` preserves the original manifest and changes only `max_tokens`. Its provenance file records both hashes. This adjustment precedes the full RULER evaluation; the original-budget development outputs remain available.

The passage audit also covers the complete RULER manifest. It flags 25 of 4,992 generated documents, all in the QA tasks, for passages of at least 32 normalized words shared with fitting data. The final report keeps all cases and adds a passage-match sensitivity analysis; a different synthetic seed alone does not establish absence of shared text.

The pinned QA generator could loop forever when its document-count decrement crossed below the number of required evidence documents. [The recorded patch](patches/ruler-qa-minimum.patch) preserves that minimum and raises an explicit error if the evidence itself cannot fit. It does not discard questions or trim their evidence.
