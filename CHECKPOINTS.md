# Adapter files

Each model direction has a separate fitted adapter. The two answer-tuned files contain the 384-update model from the follow-up study. The four original release files are listed for comparison. They contain fitted projections, the small alignment gate, the fixed receiver chat-header cache and receiver rotary coefficients. The files omit both language models. The original reference for both answer-tuned files is the key-corrected adapter in the same direction.

| File | Direction | SHA-256 |
| --- | --- | --- |
| forward-near-miss.safetensors | Ministral 3 8B to Qwen3 14B, lexical map with a final near-miss update | `d37dde5a35126f8a5dd2b72398a13c8e12f2d0f230301a5af9909ca4d8d5666e` |
| forward-lexical-tuned.safetensors | Forward, completed-prompt lexical mapper with 1,280 answer updates | `348a17cb79cd9d0a2ecf37b3d1601d7d1cc14a2877661615e1fdd2472b4984a8` |
| reverse-lexical-tuned.safetensors | Reverse, completed-prompt lexical mapper with 1,280 answer updates | `ec4b60b81824a8721706fe814f1cc68d0f7e60a55eb7ddfe01f17db73d9496a1` |
| forward-answer-tuned.safetensors | Ministral 3 8B to Qwen3 14B, answer-tuned | `b478bae27df0bc198a283a3a660c41cbcdbdc592d760e8b5b6a4927dfd818ca9` |
| reverse-answer-tuned.safetensors | Qwen3 14B to Ministral 3 8B, answer-tuned | `7f32978a0ccacecc8aad8407ac35d6b3561ebba1352a5d4ed3347442d8777879` |
| forward-key-corrected.safetensors | Ministral 3 8B to Qwen3 14B | `e444ed7f6717b61559922940b24018d49ecd42708a88d9eac36801a409a4a152` |
| reverse-key-corrected.safetensors | Qwen3 14B to Ministral 3 8B | `f842d056c9e044a133bcb852f7ae98c8b25429b4378de040cb656c0b0d39a2c2` |
| forward-learned.safetensors | Forward, original learned window | `bec1bf111ac0971e9c68b9119bcf2a25e72afa42af1ca059e350c59612dcedaa` |
| reverse-learned.safetensors | Reverse, original learned window | `4416da716d6d108f224df540a5edd0ef325555670da2b8fca7ad38ba10c0a7f1` |

Each file includes its model pair, pinned model revisions and alignment method in its metadata. The sender rejects a model revision mismatch. Expect about 323 MiB per forward file and 275 MiB per reverse file. These hashes identify the supplied exports. A fresh calibration on different hardware may yield different bytes.

The packet audits in `evidence/packet-*.json` use a fresh receiver process. They compare a serialized KV tensor against the research implementation and record both the model's answer and the expected answer. A bit-identical cache establishes execution fidelity for that example.

The completed-prompt lexical weights are larger than the original projections. Expect about 643 MiB forward and 547 MiB reverse. The receiver cache tensor keeps the same shape.
