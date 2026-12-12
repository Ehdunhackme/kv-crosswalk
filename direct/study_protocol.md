# Learned alignment study

Design fixed after the exploratory 48-document ridge fit on seed 831 and its 32 copying cases. Both direction-specific confirmatory runs use the same examples. Use Ministral 3 8B and Qwen3 14B in each direction. Fit each adapter separately. Both language models stay frozen.

Calibration uses 64 synthetic manifests from seed 1409 and 64 ASCII, 45-140 word passages from distinct SQuAD 1.1 training articles, without their questions or answers. The test set contains 32 one-letter manifests (seed 2027, eight layouts, both swap directions in each boundary group) and 20 extractive questions drawn from distinct SQuAD development articles. Allow references of up to eight words. Select the corpus from seeded shuffles before model inference. Test document strings and articles are excluded from calibration. Each model direction uses four alignment methods with the same single-layer depth correspondence and ridge penalty.

1. Last completed source token.
2. Byte-overlap average over completed source tokens.
3. Fixed soft weights over the three most recent completed source tokens. The logit is minus 0.85 times token age, plus 0.9 times the fraction of receiver bytes overlapped.
4. A learned soft weighting over exactly the same candidates. Each receiver layer has separate gate parameters for keys and values. The gate uses byte overlap and distance, source-token length, token age, source KV norm and cosine similarity to the latest completed source row. It starts at the fixed weights. Fit the gate on calibration data by minimizing receiver-KV reconstruction error with the fixed-window projection held constant. Then refit one ridge projection using the learned alignments. Use three shuffled epochs, Adam, learning rate 0.025, normalized stream losses and seed 1421. All four arms use identical data, base K/V geometry and decoding settings. Only the gate uses these additional weights.

The primary comparison is the paired change in strict identifier copying between the learned gate and its fixed-window control. Report every arm. Other outcomes are whole-ID candidate preference, both versions correct, normalized SQuAD exact match and token F1. Include native prefill and a header-only baseline. Report paired bootstrap intervals using layout and article respectively. Small samples and one unordered model pair limit inference. Rank candidates without supplying them during free generation. Coarse source tokens can conceal bytes that a finer receiver token would need before the source token ends.

Record synchronized mapping and source-prefill time separately on a small fixed sample as a descriptive diagnostic if available. Reported quality is the primary outcome. This implementation runs dense PyTorch operations on one GPU.
