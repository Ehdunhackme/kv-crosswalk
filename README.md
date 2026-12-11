# KV Crosswalk

A source-KV-only cache translator for models with different tokenizers. The sender builds a receiver-shaped key/value cache from its own model's cache and token offsets. A fresh receiver imports the packet and answers a question. The two measured directions are Ministral 3 8B → Qwen3 14B and Qwen3 14B → Ministral 3 8B.

## Final smaller-to-larger replication

On two untouched 128-prompt ID tests, the forward adapter with near-miss training copied 125/128 and 119/128 exactly. In a live conditional run, retrying the original document only for an absent ID gave 256/256 exact main-set answers with 12 native retries. Both models stayed frozen. Testing also included a different record format and independent passage questions. [Final results and scope](NEAR-PERFECT.md) · [Case-level evidence](evidence/contrast/)

## Exact copying on two new holdouts

The completed-prompt lexical adapter copied 124 and 122 of 128 IDs forward and 124 and 128 of 128 reverse on the two sets. Each tested ID was absent from training. The study also measures exact copying after tokenizer splits, performance on a new record format and 24 passage questions, and how often a native retry would be needed. [Results and conditions](PRECISION.md) · [Raw prompts and predictions](evidence/precision/)

## Previous answer-tuned adapter

Training the cache adapter against the receiver’s answers raised exact ID copying from 55/128 to 107/128 for Ministral → Qwen and from 9/128 to 124/128 for Qwen → Ministral. Native prefill scored 128/128 in each direction. The comparison pools two held-out ID sets. Both base models stayed frozen.

[Follow-up results and remaining errors](IMPROVEMENTS.md) · [Raw generations](evidence/answer-fit/) · [Reproduction](REPRODUCE.md) · [Checkpoint hashes](CHECKPOINTS.md)

Each direction uses its own adapter. Training used 256 synthetic manifests and 128 SQuAD training questions. The update folds into the original projection. We evaluated on unseen IDs, tested requests for another depot, and scored fresh questions from 20 held-out articles.

## Original calibration study

**Correcting the mapped keys improved exact copying in the forward direction.** With frozen weights on a fresh set of 64 one-letter ID swaps, the original adapter copied 5/64 and the key-corrected adapter copied 22/64. Native Qwen copied 64/64. In reverse, the corresponding results were 0/64, 2/64 and 64/64. One model pair and short inputs limit the claim.

[Original three-page brief](kv-crosswalk-brief.pdf) · [Related work and method](RESEARCH.md)

## What changed the result?

A learned gate chooses among up to three source tokens whose text has finished by the end of the current receiver token. The gate improves neither direction's strict copying over a fixed gate in the original 32-case comparison. A diagnostic on a different seed found a more consequential intervention. Replacing native cache rows at both competing IDs restored 14/16 answers forward and 16/16 reverse. Replacing the same number of non-ID positions restored 0/16 in each direction. These repairs use the native receiver cache and serve as diagnostic controls.

To build an intervention usable at inference, I fitted a per-head correction to match the mean and covariance of mapped keys to native keys on calibration data. I folded it into the existing affine projection. The mapping operation keeps the same parameter count and requires no native document prefill. The gate and baseline fit used 64 synthetic manifests and 64 passages from distinct SQuAD training articles. All language-model weights stayed frozen.

| Exact copies | Forward original | Forward corrected | Forward native | Reverse original | Reverse corrected | Reverse native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First correction test, 32 cases | 3 | 18 | 32 | 0 | 0 | 32 |
| Independent replication, 64 cases | 5 | 22 | 64 | 0 | 2 | 64 |

On the replication, the forward paired change was 26.6 percentage points (descriptive 95% layout-bootstrap interval 15.6 to 39.1). The reverse change was 3.1 points (0.0 to 9.4). Each direction used the same 16 layouts with both tokenizer groups and both swap versions.

On 20 extractive questions from distinct SQuAD development articles, mean F1 changed from 27.4 to 45.7 forward and from 27.4 to 37.3 reverse. Native F1 was 90.2 and 89.0 respectively. These are the same QA questions across comparison stages. Raw outputs let you inspect the receiver's no-document baseline, partial answers and formatting errors.

## Try the artifacts

To recompute the tables from the included predictions on a CPU:

    python -m direct.report evidence

To run the sender and receiver using the supplied forward key-corrected checkpoint:

    bash bin/prepare-direct
    bin/kvx handoff pack --adapter forward-key-corrected.safetensors --document examples/manifest.txt --out manifest-cache.safetensors
    bin/kvx handoff answer --cache manifest-cache.safetensors --question "What is the confirmation ID for the North depot? Reply with only the exact ID, preserving the case and hyphens."

The audited example returned `MBF-CCT-63`. The receiver imported 101 prefix positions, processed the 39-token question suffix and continued one token at a time. The exported packet contained one KV tensor and model metadata. Independent forward and reverse packets matched their in-process reference tensors bit for bit. See the four packet traces in [evidence](evidence/).

## Scope

The pipeline uses the same implementation in both directions and fits separate maps. Both checkpoints expose eight KV heads of width 128. The measurements cover exact-offset ASCII text, short contexts and one unordered pair. Mapping timings are component measurements on one H100. Whole-request serving speed, production accuracy, generalization to other checkpoints and tokenizer-normalization edge cases require separate evaluation.

[Research protocols and implementation](direct/) · [Raw predictions and controls](evidence/) · [Code license](LICENSE) · [Data and model attribution](DATA_LICENSE.md)
