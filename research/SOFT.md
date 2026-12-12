# Can learned alignment preserve long identifiers?

On this small pilot, the answer depended more on whether the receiver could reread the text. A learned alignment layer brought attention slightly closer to the receiver’s own attention. It still missed five of eight forward lookups and seven of eight reverse lookups. Both repair methods recovered all eight in each direction.

[Scores and run metadata](../evidence/soft-v3.json) · [Training](attention_fit.py) · [Inference](soft_transfer.py) · [Tests](test_soft.py)

## Same questions, four methods

| Method | Ministral → Qwen IDs | HotpotQA F1 | Qwen → Ministral IDs | HotpotQA F1 |
| --- | ---: | ---: | ---: | ---: |
| Joint map | 4/8 | 66.7 | 1/8 | 25.0 |
| Joint + 128-token repair | 8/8 | 66.7 | 8/8 | 25.0 |
| Soft alignment | 3/8 | 66.7 | 1/8 | 19.4 |
| Soft + adaptive repair | 8/8 | 66.7 | 8/8 | 19.4 |

The [pilot](soft_pilot.py) selected 14 questions by hash after excluding the [previous quick sample](quick.py). Both directions used the same six UUID lookups (four at nominal 16k, two at 4k), two numeric lookups at 16k and six HotpotQA questions. Actual document lengths vary by tokenizer. We scored the exact set of IDs after removing echoed question keys, and answer F1 for HotpotQA. Greedy decoding stopped at 128 tokens. Scores include truncated generations. When a repair skipped a question we reused the unchanged answer.

The forward soft map fixed one lookup and lost two. In reverse, one partial answer accounts for the entire F1 drop. One seed and six QA questions give little information about generalization. These questions differ from the SQuAD and UUID development sets in the [earlier comparison](EXPERIMENTS.md).

### What the receiver reread

Both repair methods can see the original text and the question. All eight ID questions had a unique structured key. The requested value can sit inside the reread window, so these successes say little about distant relationships in the transferred cache.

The [older method](identifier_repair.py) reads 128 tokens around a matching key. The [adaptive method](adaptive_repair.py) first runs a question pass over the translated cache. It uses attention from three layers, unique key matches and the spread of the alignment weights to pick one contiguous region or skip repair. This is a rule-based decision. The pilot allowed up to 192 tokens and at most a quarter of the document. Each question gets its own cache buffer.

The adaptive method reread a median of 160 tokens per ID and added 144 ms forward and 116 ms reverse, including the routing pass. On HotpotQA it reread 64 tokens on one forward question and skipped the other 11 direction–question pairs. The answer score stayed the same on that question.

## How the adapter learns

1. **Align the tokens.** [CrossAlign](soft_alignment.py) uses the receiver token embedding as a query. It compares that query with sender embeddings in the same shared byte group and one neighboring token on either side. A learned gate blends these weights with uniform pooling. Every layer pools sender keys and values with the same weights. Access to the next token assumes the entire document is available.
2. **Match attention and readouts.** The [training loop](attention_fit.py) captures queries from the receiver reading the original text. It holds those queries fixed and compares native and translated attention over document positions. The loss adds attention KL divergence to 0.25 times the relative mean squared error of the attention-weighted values. It samples four layers per step and uses answer tokens only for supervision.
3. **Train on longer documents.** Each direction had 24 updates, split evenly between natural examples, generated UUID registries of at least 4,096 tokens and registries of at least 16,384 tokens. The longest documents reached 17,651 receiver tokens forward and 17,751 reverse. Both language models and the joint map stayed frozen. Each direction learned a separate alignment layer.

## Time to build a translated prefix

Four additional synthetic registries per direction, each at least 16,384 receiver tokens, followed one warmup. The [control](soft_control.py) shuffled execution order. Times are medians from text through sender prefill and translation on one H100 80 GB. They exclude repair, question processing, generation and network transfer. KL is the mean over sampled teacher queries and layers. Lower is closer.

| Path | Forward ms | Forward KL | Reverse ms | Reverse KL |
| --- | ---: | ---: | ---: | ---: |
| Joint | 921.7 | 3.646 | 1,357.4 | 1.766 |
| Soft, PyTorch | 857.7 | 3.588 | 1,313.3 | 1.737 |
| Soft, Triton | 863.2 | 3.588 | 1,324.0 | 1.737 |

The soft paths also switch projection inputs and weights to BF16. The comparison with Joint therefore mixes precision, alignment and implementation changes. There is no native receiver timing in this pilot.

The [Triton kernel](fused_map.py) fuses projection, bias, optional key RMS normalization and rotary position encoding for 128-wide heads. It accumulates in FP32. In a [single-layer test](check_fused.py) at 16,384 tokens, fusion reduced 1.45 ms to 1.27 ms with normalization. Without normalization it took 1.25 ms versus 1.23 ms in PyTorch. PyTorch was slightly faster for the full soft prefix in both directions. The largest layerwise relative L2 error against the BF16 PyTorch path was below 0.000023 on the first document in each direction.

## Run the pilot

View all saved scores on CPU with `python examples/results.py`. The GPU commands below use the [bidirectional setup](../REPRODUCE.md#expanded-bidirectional-study) and run from the repository root. The measured environment used PyTorch 2.11.0+cu130, Triton 3.6.0 and Transformers 5.23.0. Allow room for both models, their embedding tables and the sender’s pre-normalization states. This runner keeps both models on one GPU.

- Training reads `.cache/research-v2/train.jsonl` and `results/research-v2/joint-copy-768/{forward,reverse}/portable.safetensors`.
- Evaluation reads `ruler/manifest.jsonl` and `full-manifest.jsonl` under `.cache/research-v2/`.
- Skip fitting when you already have the matching `soft-v3` checkpoints. Training refuses to overwrite them. The loader checks the parent and alignment hashes.

```bash
for direction in forward reverse; do
  bin/research-v2 attention_fit --direction "$direction" --steps 24 --long-tokens 16384
done
```

Try one question. In the forward run the model returned `MBF-CCT-63`. The sample has 98 receiver tokens, so the router skipped repair. Omit `--budget` to disable repair or use `--backend torch` to run the reference projection.

```bash
bin/research-v2 soft_answer --direction forward --backend triton --budget 128 \
  --document examples/manifest.txt \
  --question 'What is the confirmation ID for the North depot? Reply with only the exact ID.'
```

Run the paired subset and the controls. The last command validates the saved pilot against its inputs and regenerates `evidence/soft-v3.json`. The report stores scores and hashes without passages or generated answers.

```bash
bin/research-v2 check_fused
for direction in forward reverse; do
  bin/research-v2 soft_pilot --direction "$direction" --backend triton
  bin/research-v2 soft_control --direction "$direction"
done
bin/research-v2 soft_report
```
