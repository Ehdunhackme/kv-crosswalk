# Which input controls a copied ID?

The released translator uses source hidden states and target-side document tokens. When both describe the same text, exact recall alone cannot attribute a copied ID to either input. This follow-up uses the public source-row injection API. Its protocol was recorded before running any crossed-input case.

Use the short one-letter set at seed 211. Keep every swap pair whose complete document has identical token offsets across versions separately for each tokenizer. This allows the source and target tokenizers to disagree with each other while keeping each model's positions fixed throughout the intervention. Eleven pairs qualify, six aligned and five locally mismatched.

For each pair, extract source rows for both documents. Build each recipient cache twice using the recipient's document tokens and either its own source rows (identity control) or the swapped document's source rows (conflict). Keep both swap directions. Use the same free-response question throughout. Score whole-ID preference and greedily generate one answer from every cache. Compare identity-control outputs and margins against the ordinary translated path from the paired preference study.

Report whether each conflicting free answer matches the recipient text's North ID, the donor states' North ID, or neither. Positive margin means the target prefers the recipient ID over the donor ID. The denominator comprises 22 recipient documents from 11 pairs. A source-row intervention changes the donor representation of the whole document. The target-side path includes all downstream uses of recipient token IDs. The intervention cannot isolate a particular layer or reproduce OneTriangle's KV-only architecture. Conflicting inputs are an artificial diagnostic.
