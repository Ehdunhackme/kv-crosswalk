# Data and model attribution

The benchmark code and synthetic manifests are available under the MIT license in LICENSE.

The natural-language passages, questions and answer strings in the study evidence are selections from Stanford Question Answering Dataset v1.1 by Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev and Percy Liang. The original contexts are drawn from Wikipedia. SQuAD distributes the dataset under Creative Commons Attribution-ShareAlike 4.0. The selected dataset material in this release retains that license. The evidence includes the original article titles and question IDs. The benchmark appends a short-answer instruction to each question. [Dataset](https://rajpurkar.github.io/SQuAD-explorer/) · [Paper](https://arxiv.org/abs/1606.05250) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

The original model weights and tokenizer files are fetched from their publishers at the revisions in the run metadata. The learned adapter contains fitted weights, a small native chat-header cache and rotary coefficients specific to its receiver. The source archive contains no base model weights. Consult the upstream model cards for their terms. [Ministral 3 8B Instruct](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) · [Qwen3 14B](https://huggingface.co/Qwen/Qwen3-14B)

The pinned Ramp Labs / Base Labs implementation supplies model loading, chat rendering and the Hugging Face cache import and decoding utilities. The direct-KV experiments fit their own projections and alignment gates. [Upstream code](https://github.com/b10-tv/speculative-encoding/tree/8521061a90e6607ee4faa3f07a8a47210ab1bc39)

## Public benchmark material

The public benchmark downloads pinned upstream copies of BoolQ validation, HotpotQA distractor validation, QuALITY v1.0.1 HTML-stripped development, and the LongBench v1 Qasper test split. The compact evidence files contain identifiers, document hashes, short reference labels or answers, and model outputs. Reconstruct the input texts from the pinned sources with the data-preparation command. The repo's code license covers the benchmark runner. Each dataset retains its upstream terms.

- Clark et al., *BoolQ: Exploring the Surprising Difficulty of Natural Yes/No Questions*. [Dataset and paper](https://github.com/google-research-datasets/boolean-questions)
- Yang et al., *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*. [Dataset and scoring](https://hotpotqa.github.io/)
- Pang et al., *QuALITY: Question Answering with Long Input Texts, Yes!*. The publisher identifies the source of each article and its license in the data. [Dataset repository](https://github.com/nyu-mll/quality)
- Dasigi et al., *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers*, via Bai et al., *LongBench*. [Qasper](https://allenai.org/data/qasper) · [LongBench benchmark](https://github.com/THUDM/LongBench/tree/main/LongBench)

The expanded study also uses QuALITY's training split and NVIDIA's Apache-2.0-licensed [RULER generators](https://github.com/NVIDIA/RULER/tree/db43f92ff634bbce1c33d1fb15858aec4bba509a). RULER's external essay and QA corpora retain their original terms. Downloaded papers, model weights, essays and full dataset contexts stay in local cache directories; the literature record contains citations and source hashes.
