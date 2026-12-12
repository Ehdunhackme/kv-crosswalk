# Method and information boundaries

The current experiment translates a complete document prefix before the receiver sees the question. It fits one adapter per ordered model pair. It does not establish a universal adapter for unseen models or support incremental token-by-token cache updates.

```mermaid
flowchart LR
    D[Document] --> S[Sender tokenizer and prefill]
    D --> T[Receiver tokenizer: byte offsets]
    S --> K[Source keys and values]
    K --> A[Shared-boundary groups]
    T --> A
    A --> M[Layerwise affine maps]
    M --> R[Receiver normalization and RoPE]
    R --> C[Native header + translated document cache]
    C --> G[Receiver generation]
    Q[Question] --> G
```

## Token alignment

Each tokenizer supplies spans in the original text. The runtime converts character offsets to UTF-8 byte offsets. It keeps repeated spans caused by byte-fallback tokens and assigns whitespace gaps to the following token.

The intersection of source and receiver token-end boundaries divides the document into groups. A group's source states are averaged, and every receiver token in that group receives that average before projection. For a toy span `[0, 6)`, three source pieces and two receiver pieces can therefore share one complete group. No padding tokens are invented and no source piece is silently dropped.

This follows the shared-boundary idea in KV-Lingo, with target-row averaging in this implementation. Within a group, a source state can include bytes beyond the end of a particular receiver token. That is permitted by this complete-prefix protocol: all document bytes are available before any question or answer tokens. It must not be described as a causal streaming translator.

### An information limit of this pooling rule

If two receiver rows get the same aligned feature vector, a deterministic tokenwise mapper produces the same unrotated key and value predictions for both. Extra source layers or a larger tokenwise network cannot distinguish those rows without another input. Receiver RoPE distinguishes key positions, but it does not separate their identical value predictions.

For a group with native value vectors $v_1,\ldots,v_m$, any shared value prediction $y$ therefore has the squared-error lower bound

$$\sum_{j=1}^{m}\lVert v_j-y\rVert^2 \;\geq\; \sum_{j=1}^{m}\lVert v_j-\bar v\rVert^2.$$

Equality occurs at the group mean $\bar v$. The bound concerns cache reconstruction, not answer accuracy. It explains why adding parameters alone cannot recover distinctions erased by this alignment.

Byte-overlap weights distinguish more receiver rows, but one source token covering several receiver tokens can still give identical inputs. The token-identity experiment appends receiver-local first-layer projections to address that remaining ambiguity. It still needs contextual source states to model context-dependent changes in deeper layers; this must be checked with an identity-only ablation if the experiment succeeds.

## Projection and normalization

For receiver layer `l`, the mapper concatenates aligned states from three neighboring source layers around the same relative depth. The baseline key map reads source keys and the value map reads source values. The joint variant gives each map both source streams, in source-layer order: `[K_s, V_s, K_(s+1), V_(s+1), ...]`. Its key and value outputs still have separate weights. This remains an affine map; joint inputs add information and parameters without introducing a nonlinear network. The six-layer separate-K/V pilot matches the three-layer joint variant's input width.

The source and receiver have independent layer counts, KV-head layouts, token counts and header lengths.

The first pilot removes source RoPE, projects stored keys, restores the receiver's key-norm magnitude, and applies receiver RoPE. The revised experiment maps pre-normalization keys and then applies the receiver's actual key normalization and RoPE. Source layers with key normalization retain their pre-normalization keys during prefill; this adds a sidecar to the ordinary source cache. Source layers without key normalization can recover unrotated keys from their stored cache.

The receiver header is computed natively once. Document keys use receiver positions beginning immediately after that header. The implementation uses the model's configured rotary frequencies at the actual sequence length. Removing the old 4k lookup-table limit does not extend a model beyond its configured context window.

## Fitting and selection

Centered ridge regression initializes the affine maps from 128 training documents. Each document contributes at most 192 uniformly spaced positions, while the model still processes the complete selected prefix. The calibration lengths cycle through 512, 1k, 2k and 4k tokens.

A rank-32 residual then changes each map. Both base models remain frozen; gradients pass through the receiver into the adapter. The loss is forward KL from the receiver's native-cache next-token distribution to its translated-cache distribution. Training alternates natural-text continuations with question-and-answer continuations. Question-answer examples include a short instruction-boundary region in the loss, so answer formatting is trained as well as content.

The original pre-normalization fit uses 384 optimizer updates, four documents per update, AdamW, a learning rate of `1e-5`, a 32-update warmup and gradient clipping at 1.0. Training prefixes reach roughly 8k for continuation examples, with question-answer documents capped at 12,288 tokens. Longer test documents therefore measure length generalization. Thirty-two development loss cases select a checkpoint every 64 updates; the initial ridge map is eligible to win. Separate generated-answer checks test whether lower KL improves the intended behavior.

The copying pilots replace one of four training examples with a generated registry lookup and include copying examples in calibration and development loss. Training, calibration, development and final synthetic benchmarks use separate random-seed namespaces. The initial controlled pilots use 128 updates; the selected joint candidate is being extended to 768 updates. Its first 128 forward updates and optimizer state are retained in the extension. Changing the development mixture also changes the meaning of the aggregate KL; compare like mixtures.

The described-method reference uses an uncentered ridge map with zero bias and absolute regularization 0.01, rank-16 residuals and eight natural-continuation examples per update. Its 384 updates process as many examples as the joint candidate's 768 four-example updates. It is an independently documented adaptation of the public recipe, with its differences recorded in `reference-spec.json`, rather than a reproduction of proprietary weights or serving code.

The article split and training data hashes are fixed. Full-document overlap is checked against the complete public evaluation manifest. There is one training seed in the current experiment. Evaluation bootstrap intervals quantify variation across documents, not variation from retraining the adapter.

The fitted forward map is substantial even though only its residual is optimized. The checkpoint tensor shapes give these counts; storage excludes biases, native headers, normalization data and any token lookup table:

| Forward features | Dense map parameters | FP32 map storage | Rank-32 trainable parameters |
| --- | ---: | ---: | ---: |
| Three-layer separate K/V | 251,658,240 | 960 MiB | 10,485,760 |
| Three-layer joint K/V | 503,316,480 | 1,920 MiB | 18,350,080 |
| Six-layer separate K/V | 503,316,480 | 1,920 MiB | 18,350,080 |
| Overlap plus receiver token identity | 335,544,320 | 1,280 MiB | 13,107,200 |

Training a low-rank residual does not make the exported dense ridge map small. Memory and mapping work must include the full fitted map.

## Pooling implementation

The original implementation forms prefix sums over source positions and subtracts them at group boundaries. The experimental segment backend computes each group mean directly with `embedding_bag`. It retains repeated byte-fallback contributions and the joint variant's feature order. It avoids a document-wide cumulative sum, but changes floating-point reduction order. CPU equivalence tests, generated-answer checks and longest-document logits therefore precede any benchmark adoption. A backend's measured quality and timing must come from that same backend.

## Native repair and serving costs

Development ablations test native initial-token replacement, receiver recomputation of the last 128 document tokens, and native first-layer KV projection. Tail recomputation attends to the translated earlier cache, so it is an approximate repair. Its states are not equivalent to full native prefill.

The first layer's keys and values depend on token embeddings and local normalization/projection, before that layer attends across the document. They can be computed without running deeper receiver layers. This experiment still uses receiver-derived weights; a sender-only implementation would need the projection data or a precomputed token lookup table. BF16 matrix shapes can introduce small numerical differences from the native full-prefix calculation, which the control records.

The portable plain mapper exports receiver key-normalization weights, rotary frequencies and the native header alongside the fitted maps. Its sender process loads its own model and the receiver tokenizer. The receiver process loads its own model and a KV-only packet, then reads the question. Sender-side mapping produces the full receiver KV payload, so cross-family transfer alone does not reduce transport bytes.

Full-request timing includes tokenization, source prefill, mapping, receiver cache import and first-token selection. Cached-source handoff timing excludes source prefill and states the sidecar requirement. Native timing uses a single optimized full-prompt prefill. Quality evaluation builds native prefixes in memory-bounded chunks; different BF16 matrix shapes can produce small numerical differences. All current measurements use one H100 at batch one; they do not measure network transfer or concurrent vLLM serving.

Timing reports peak allocated CUDA memory with both models and the adapter resident. That number is not the footprint of a standalone native receiver. Sender-only packet creation records its own peak separately. Packet bytes describe the full translated receiver cache; they do not include a measured network transmission.
