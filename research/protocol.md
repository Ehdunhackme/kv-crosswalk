# Bidirectional cache-transfer research

The target is accurate, faster context handoff for Ministral 3 8B ↔ Qwen3 14B. Both directions require independent fitted adapters and results. The earlier short-ID adapter and public benchmark files remain reference measurements.

## Selection and evaluation

Use training-split documents for fitting and a disjoint, article-level development split for checkpoint selection. Keep benchmark questions and reference answers out of training. Previously published benchmark items may be used to diagnose failure mechanisms, with this use stated explicitly. Final evaluation must enumerate every case in BoolQ validation, HotpotQA distractor validation, QuALITY dev and LongBench Qasper test. Record context-window failures and runtime errors per case. A completed run requires one terminal outcome per expected case and explicit coverage counts. Expand long-context evaluation with RULER and LongBench tasks after runtime validation.

Successful completion requires every expected result to have a resolved output; saved errors do not count as successful cases. The fixed RULER grid contains 13 task configurations, three lengths (4k, 8k and 16k), and 128 questions per task/length. Before its first full evaluation, the generation allowance was fixed at 512 tokens for all arms after the independent development run revealed native-answer truncation under the generator's short budgets. Retain those original-budget development outputs and identify their protocol when comparing pilots.

## Initial experiments

1. Check the memory-bounded runtime against the original export. Test both directions and native cache reinsertion.
2. Diagnose existing ridge and answer-tuned checkpoints with native first-token repairs, tail recomputation, and key rescaling.
3. Fit complete shared-boundary token groups using public training documents. Train the adapter with receiver continuation KL and a mixture of document and question-answer continuations at multiple context lengths.
4. Compare a linear residual, additional source layers, and attention-aware reconstruction only when the development losses justify the added capacity.
5. Measure both total source-prefill-to-answer latency and handoff latency when the source cache already exists. Report mapping, native recomputation, cache bytes, and peak GPU memory separately.

Model weights stay frozen during adapter fitting. Native recomputation is included in reported latency and identified in every result. The total path includes the source cost. The handoff measurement starts after the source cache exists.

The pre-normalization experiment captures pre-key-normalization states during source prefill where needed. These are extra states beyond a stock normalized KV cache; report their storage and the capture requirement. The forward Ministral source does not need this Qwen-specific sidecar. Cached-source timing must identify whether it assumes ordinary KV or augmented source states. Any first-layer projection experiment must also disclose its receiver-derived weights or lookup table, even though it avoids deeper receiver prefill.

## Comparison and figures

OneTriangle's reported model pairs differ from this pair. Reproduce its described ridge-plus-continuation-distillation and sink/tail baseline on this pair. A claim of superiority needs matched models, workloads, runtime conditions, and uncertainty on paired differences. Published plots supply reference observations, with their original conditions identified.

Figures use vector PDF and SVG plus PNG previews, 9–10 point text at final paper size, consistent method colors and marker shapes, and captions specifying sample count and uncertainty. Quality uses document-cluster bootstrap intervals. Latency uses paired measurements with warmup and arm-order randomization. Keep task metrics separate and show both transfer directions.

The matched figures compare fitted recipes. Each diamond in the public panel shows the joint recipe's score minus the separate recipe's score on the same questions. Positive differences favor the joint recipe. Horizontal lines are 95% percentile intervals from 3,000 paired document resamples for one fit. Each speed ratio divides the native receiver's time to first token by the full transfer time on the same text, including sender prefill. A ratio above one favors transfer. The figure reports the median of those ratios over 16 distinct documents per task spanning length quantiles. Its descriptive intervals use 3,000 resamples of those documents. The two methods run in separate timing sessions. The RULER difference plot shows all 39 task and nominal length combinations per direction. Each point covers 128 generated questions. These are pointwise intervals with no multiple-comparison correction.

## Runtime selection before public evaluation

The primary comparison fixes the 768-update joint K/V adapter against the 384-update independent adaptation of the published recipe. Each sees 3,072 training examples per direction. The candidate changes the inputs, objective mixture, rank and update schedule together. The primary comparison measures the combined effect of those choices. The shorter equal-width experiment addresses the separate question of whether more source layers could explain the pilot gain.

Use one common pooling backend for both methods and both directions. The selector audits all 312 natural and 224 synthetic private questions for each method, direction and backend. For each method and direction separately, compute the changes from cumulative sums to segmented means in SQuAD F1, QuALITY accuracy and the unweighted mean across the 14 synthetic task/length cells. Use segmented means only when all 12 changes are at least −2 points and the median of 32 paired full-request latency ratios is below one. The paired probe has four documents at each of two lengths for each method and direction. The two-point threshold expresses a practical preference. It gives no statistical guarantee of equivalence. Preserve the individual task scores, timings and both backends' outputs.

The 512-token generation budget for RULER remains fixed. Report the upstream substring score and a secondary identifier-set check on all retrieval cases. The latter ignores echoed query keys and requires all requested complete identifiers with no additional ones. It ignores repetitions, case and order. For single answers, group by the first answer byte's position in the document, using equal thirds. Multiple-answer cases retain their own group. The actual document lengths in both tokenizers accompany the nominal 4k, 8k and 16k generator settings.
