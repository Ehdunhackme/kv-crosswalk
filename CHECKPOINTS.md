# Adapter files

The four optional safetensors files accompany the source archive. They contain fitted projections, the small alignment gate, the fixed receiver chat-header cache and receiver rotary coefficients. The files omit both language models. For the strongest forward configuration in this release use `forward-key-corrected.safetensors`.

| File | Direction | SHA-256 |
| --- | --- | --- |
| forward-key-corrected.safetensors | Ministral 3 8B to Qwen3 14B | `e444ed7f6717b61559922940b24018d49ecd42708a88d9eac36801a409a4a152` |
| reverse-key-corrected.safetensors | Qwen3 14B to Ministral 3 8B | `f842d056c9e044a133bcb852f7ae98c8b25429b4378de040cb656c0b0d39a2c2` |
| forward-learned.safetensors | Forward, original learned window | `bec1bf111ac0971e9c68b9119bcf2a25e72afa42af1ca059e350c59612dcedaa` |
| reverse-learned.safetensors | Reverse, original learned window | `4416da716d6d108f224df540a5edd0ef325555670da2b8fca7ad38ba10c0a7f1` |

Each file includes its model pair, pinned model revisions and alignment method in its metadata. The sender rejects a model revision mismatch. Expect about 323 MiB per forward file and 275 MiB per reverse file. These hashes identify the supplied exports. A fresh calibration on different hardware may yield different bytes.

The packet audits in `evidence/packet-*.json` use a fresh receiver process. They compare a serialized KV tensor against the research implementation and record both the model's answer and the expected answer. A bit-identical cache establishes execution fidelity for that example.
