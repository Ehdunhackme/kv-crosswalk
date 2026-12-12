# Paired preference experiment

Frozen before examining scores for seed 211. This seed is separate from the initial exact-recall pilot (73) and the first one-letter challenge (107).

Eight shuffled depot layouts each supply an aligned ID pair and a locally mismatched ID pair. In each pair two versions exchange the identifiers between North and a second depot. Every version is scored as originally written and with 48 additional archived records interleaved. This yields 64 documents. The archive changes both distance and interference. Its records, layout and edit location are shared across boundary groups within each layout. Token counts are measured on each actual document.

The primary quantity is the change in the target model's full-ID log probability margin: translated margin minus native margin. A margin is log P(correct ID | document, question) minus log P(one-letter decoy | document, question). It sums the log probabilities of all target tokens spelling each ID, excluding stop tokens. Positive means the model favors the correct candidate. This score measures preference between the two specified ID continuations. We also generate a free response independently and check exact match.

Report the average change for each context, paired across swap versions and layouts. Secondary contrasts compare the change across context conditions and between tokenizer groups. Resample entire layouts with replacement for descriptive 95% intervals, keeping all matched records together. Eight layouts limit precision. The boundary groups use different ID strings, so an association alone cannot establish a tokenizer effect.

For the assignment-blind control, both candidates receive scores under the identical, ID-free document and native target cache. Swapping their labels should reverse the margin and give zero mean for each pair. Check that candidate tokens decode exactly, preserve the free-response question tokens, and never enter the document encoder. Use greedy decoding, one frozen checkpoint, and the pinned model pair throughout.
