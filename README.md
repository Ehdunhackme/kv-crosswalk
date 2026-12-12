<h1 align="center">KV Crosswalk</h1>

<p align="center">
  Cross-tokenizer KV cache transfer between <strong>Ministral 3 8B</strong> and <strong>Qwen3 14B</strong>
</p>

<p align="center">
  <a href="research/METHOD.md">Method</a> ·
  <a href="REPRODUCE.md#expanded-bidirectional-study">GPU setup</a> ·
  <a href="research/EXPERIMENTS.md">Results</a> ·
  <a href="figures/README.md">All figures</a>
</p>

Ministral reads a document. Qwen answers questions using Ministral’s cached keys and values. A trained adapter groups tokens that cover the same span of text, then translates the cache. A second adapter handles the reverse direction. Both models stay frozen.

## Time to first token

At 16k tokens, Qwen produced its first token **3.32× faster** when Ministral’s cache was ready. Including Ministral’s reading time reduced the speedup to **1.09×**.

| Direction | Receiver reads text | Full transfer | Cache ready |
| --- | ---: | ---: | ---: |
| Ministral → Qwen | 1,079 ms | 988 ms | **325 ms** |
| Qwen → Ministral | 646 ms | 1,362 ms | **266 ms** |

![First-token latency from 256 to 16k tokens for both directions](figures/research-v2/segmented-ttft.png)

Medians over 16 requests per length on one H100. Timings exclude repair and network transfer. [Timing data](evidence/segmented-timing/)

## Repairing a missed lookup

The receiving model can use the question to find a unique term in the document and reread 128 tokens around it. On a small test, this recovered **16/16 IDs in both directions**, up from 7/16 and 0/16. The answer can fall inside that window.

![ID retrieval and HotpotQA F1 before and after repair](figures/research-v2/quick-anchor.png)

On eight HotpotQA questions, repair lowered Qwen’s F1 from 60.6 to 48.1. Ministral’s stayed at 45.8. [Test details](research/EXPERIMENTS.md#local-repair-after-the-question-arrives)

## Adapter diagnostics

An earlier adapter missed all 16 IDs. Replacing its keys with Qwen’s own keys recovered **8/16**. Replacing only the values recovered **0/16**.

![Native key and value substitutions in both directions](figures/research-v2/copy-diagnostic-forward-reverse.png)

<details open>
<summary>Training and adapter comparisons</summary>

| Training progress | Three adapter designs |
| :---: | :---: |
| [![Prediction error during training](figures/research-v2/development-kl.png)](figures/research-v2/development-kl.png) | [![Retrieval and QA by adapter design](figures/research-v2/copy-pilot-comparison.png)](figures/research-v2/copy-pilot-comparison.png) |
| **Matched projection size** | **Ministral → Qwen layer errors** |
| [![Adapters with matched input widths](figures/research-v2/copy-pilot-capacity.png)](figures/research-v2/copy-pilot-capacity.png) | [![Forward cache substitutions](figures/research-v2/copy-diagnostic-forward.png)](figures/research-v2/copy-diagnostic-forward.png) |

</details>

[Adapter experiments](research/README.md) · [Fixed repair comparison](research/EXPERIMENTS.md#results-with-repair) · [Soft alignment and GPU kernels](research/SOFT.md)

## Inspect the results

Print the saved scores with Python 3.10+ on CPU.

```bash
git clone https://github.com/Ehdunhackme/kv-crosswalk.git
cd kv-crosswalk
python examples/results.py
```

[Original benchmark](BENCHMARKS.md) · [Papers](research/LITERATURE.md) · [Data and models](DATA_LICENSE.md) · [MIT license](LICENSE)
