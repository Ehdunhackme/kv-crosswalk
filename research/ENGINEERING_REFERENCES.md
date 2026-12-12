# Public implementation references

Checked on 12 December 2026. These engineering sources supplement the 35-paper review in [LITERATURE.md](LITERATURE.md); they are not additional papers or independently reproduced results.

## OneTriangle's public SDK

The [SDK documentation](https://onetriangle.ai/prefill-sdk) describes a Python client for a hosted mapped-prefill service. It requires credentials supplied by OneTriangle. This page does not release mapper training code or weights. Access to the client therefore does not provide a local, matched implementation of the company's method.

## An independent implementation

[`amw720386/ultra-cross-model-kv`](https://github.com/amw720386/ultra-cross-model-kv/tree/2cf96ce038148c20983343f53794d735eb020238) is an independent project, not OneTriangle's repository. The inspected revision is `2cf96ce038148c20983343f53794d735eb020238`. No code from this repository has been incorporated into KV Crosswalk.

Its [method notes](https://github.com/amw720386/ultra-cross-model-kv/blob/2cf96ce038148c20983343f53794d735eb020238/docs/method.md) describe residual-stream features, multiple source layers, token embeddings, continuation distillation and synthetic record-lookup training. The main models use hybrid attention and recurrent states, so their implementation does not directly apply to our dense-attention pair. The notes disclose evaluation-based configuration selection and incomplete decontamination. These disclosures matter when interpreting the reported gains.

The separate [clone notes](https://github.com/amw720386/ultra-cross-model-kv/blob/2cf96ce038148c20983343f53794d735eb020238/docs/onetriangle-clone.md) describe concatenated source keys and values as inputs to each output map. That motivates a controlled `joint_kv` candidate here. The cited clone commands refer to another, private codebase. We treat them as method descriptions, not a runnable baseline available in this public repository. Increasing the feature width also increases mapper parameters and cost.

The [benchmark notes](https://github.com/amw720386/ultra-cross-model-kv/blob/2cf96ce038148c20983343f53794d735eb020238/docs/benchmarks.md) distinguish modes and acknowledge that short prompts can be processed mostly natively. They also report degraded long-context recall and describe native-cache swap diagnostics. Our corresponding safeguards are a fixed held-out evaluation protocol, explicit recomputation costs, both model directions, and oracle swaps used only to identify failures. None of that establishes a score comparison between the two projects.
