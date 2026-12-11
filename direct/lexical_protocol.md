# An explicit lexical path from the source KV cache

Expanded calibration alone tied the forward reference at 24/64 exact copies on seed 17011. Test a new architectural intervention on seed 29009, fixed before the first lexical run. Retain the expanded training documents, domain weights, frozen gate, layer pairing, greedy decoding, position handling and fitted key moment correction.

Concatenate the source model's first-layer value vector to the usual aligned source features for each receiver row. This is a document-dependent feature from the source cache, with no target token IDs, text embeddings, question or labels as inputs to the map. A stream-specific fixed scale matches its RMS magnitude to the contextual inputs on 32 calibration documents. Fit the larger joint projection using the same ridge penalty; the added feature doubles its input width. Comparisons against the original map therefore also change capacity.

The strict causal variant uses the most recent source token that has finished by the target row's end. The completed-prompt variant uses the source token containing the last byte of the target row. The latter can use the rest of that one source token when a receiver boundary falls inside it and is an offline prefill condition. Their parameter counts match. The ordinary deeper features stay prefix-causal in both.

Compare native prefill, the expanded key-corrected mapper without the new path, and both variants on 64 new cases per direction (16 layouts, both groups and swap versions). Evaluate the same 20 QA articles used in the coverage experiment for a task trade-off. Primary endpoint: strict exact copying for the causal lexical path versus the expanded mapper. Report both directions, both lexical variants, first-ID extraction and QA F1. No fitting on these outputs.

Also score the original shipped key-corrected mapper on the same fresh cases as a secondary reference. This permits a direct comparison to the previous release.

Before the first lexical outcomes, fix a further replication at seed 38053: score all five frozen arms on 64 independently generated ID cases in each direction. Compare the same maps without any further fitting.
