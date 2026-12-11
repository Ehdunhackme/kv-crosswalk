# Why test the token boundary?

One source prefill produces a sequence of keys and values at each source layer. A receiver with a different tokenizer expects a different number of positions, and its heads read those positions in another vector space. This project separates two decisions: which completed source rows are eligible at each receiver position, and how to map their features into receiver KV coordinates. It tests whether learning the first decision improves downstream outputs when the second uses a fixed calibration recipe.

## Relevant work

| Work | Method or observation | Decision in this project |
| --- | --- | --- |
| Heo et al., *Cross-Model KV Cache Transfer in LLM Families* | Remove RoPE from keys, use a calibrated ridge projection and restore the receiver's positions. Their main design selects several source layers and fits per head. | Keep a transparent baseline. Use one proportional source layer, independent key and value maps, and allow mixing across heads. This is a simplified variant. [Paper](https://arxiv.org/abs/2608.03893) |
| OneTriangle, cross-family receiver experiment | TinyLlama to Qwen3-4B transferred 187 of 192 short-record answers correctly. Their swapped-source and fresh-process controls check what information reached the receiver. | Include counterfactual swaps and a separate receiver process. Our model pair, tasks and calibration differ. [Research note](https://onetriangle.ai/blog/cross-family-cache-memory) |
| Yun et al., *HeteroFold* | Their token alignment holds the latest shared text boundary. They match feature moments and calibrate for receiver attention behavior. | Compare overlap pooling and a causal three-row gate. Our last-completed baseline can advance at a source-only boundary. The follow-up checks per-head moment matching on predicted keys or values. [Methods and Appendix B](https://arxiv.org/html/2609.32259v2) |
| Li et al., *A Universal Context-Reuse Layer for Cross-Model KV Sharing* | Study a learned translation layer across several configurations, including Qwen-to-Gemma and Llama-to-Qwen. | Treat cross-family transfer as established prior work and report each checkpoint direction separately. [Paper](https://arxiv.org/abs/2608.30963) |
| Ramp Labs and Base Labs, *Speculative Encoding* | Their decoder starts from receiver token embeddings and attends to memory built from source hidden states. The release supports 42 trained directions. | Reuse their open model loader and decoder utilities. Our mapper sees source K/V and span metadata. The earlier hidden-state pilot used their released translator and is a separate experiment. [Research report](https://labs.ramp.com/research/speculative-encoding-many-to-many-cache-translation/) |
| OneTriangle, learned translator analysis | They initialize a mapper by regression and describe hybrid native/mapped cache experiments that probe attention keys and values. | Use a fresh-seed native-cache repair experiment to localize copying errors. Then test a correction that can run without a native document cache. [Technical note](https://onetriangle.ai/blog/cache-transfer) |

## The 3-to-2 case

For the exact input `reconciliation`, the pinned Ministral tokenizer emits `re | conc | iliation`. Qwen emits `re | conciliation`. For the second Qwen row the byte-pooling baseline gives the second and third Ministral rows weights 4/12 and 8/12. Keys carry model-specific rotary positions, so the mapper removes the source rotation before combining keys and applies the receiver rotation after projection. Values use their own affine map.

The reverse direction exposes a harder case. The receiver wants a row for `conc` while the source token `conciliation` is still unfinished. A strictly prefix-causal mapper can reuse the most recent completed source row. It has no lexical evidence from the unfinished token at that boundary. The project deliberately imposes this restriction so the same alignment rule is meaningful for a streaming prefix. A full-document-only design could study controlled lookahead as a separate condition.

## Reading the evidence

Whole-ID preference scores the exact reference and a single one-letter alternative by summing token log probabilities under the same question. A positive margin only indicates which of those two strings is likelier. Greedy decoding can still produce a third string. Exact copy and paired swap success measure that distinction directly.

SQuAD questions use held-out articles and multiple accepted answers. Header-only performance includes receiver knowledge in its weights. The test uses a small, answerable and ASCII-filtered selection. Its scores describe these 20 questions. The model directions share documents. Count them as paired measurements of the same examples.

Eight layout clusters make copy-accuracy intervals imprecise. A zero bootstrap interval when both methods gave identical outcomes on all sampled layouts carries no assurance about future layouts. The repair and recoloring stages are follow-ups measured on new seeds. A native-cache repair reveals what changing a tensor does in this particular decoder. It requires target prefill and is unavailable as a deployment optimization.
