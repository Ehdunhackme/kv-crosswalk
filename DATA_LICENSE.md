# Data and model attribution

The benchmark code and synthetic manifests are available under the MIT license in LICENSE.

The natural-language passages, questions and answer strings in the study evidence are selections from Stanford Question Answering Dataset v1.1 by Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev and Percy Liang. The original contexts are drawn from Wikipedia. SQuAD distributes the dataset under Creative Commons Attribution-ShareAlike 4.0. The selected dataset material in this release retains that license. The evidence includes the original article titles and question IDs. The benchmark appends a short-answer instruction to each question. [Dataset](https://rajpurkar.github.io/SQuAD-explorer/) · [Paper](https://arxiv.org/abs/1606.05250) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

The original model weights and tokenizer files are fetched from their publishers at the revisions in the run metadata. The learned adapter contains fitted weights, a small native chat-header cache and rotary coefficients specific to its receiver. The source archive contains no base model weights. Consult the upstream model cards for their terms. [Ministral 3 8B Instruct](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) · [Qwen3 14B](https://huggingface.co/Qwen/Qwen3-14B)

The pinned Ramp Labs / Base Labs implementation supplies model loading, chat rendering and the Hugging Face cache import and decoding utilities. The direct-KV experiments fit their own projections and alignment gates. [Upstream code](https://github.com/b10-tv/speculative-encoding/tree/8521061a90e6607ee4faa3f07a8a47210ab1bc39)
