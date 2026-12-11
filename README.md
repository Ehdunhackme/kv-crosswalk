# kv-crosswalk

An exact-recall benchmark for a frozen cross-tokenizer cache translator. It asks whether a receiver can copy an identifier exactly when two tokenizers place different boundaries inside it. This experiment evaluates one supported transfer direction. Testing generalization to untrained pairs requires a separate experiment.

## Experiment

The source is Ministral 3 8B. The target is Qwen3 14B. The released Ramp Labs / Base Labs translator consumes source hidden states, predicts target states and constructs a target KV cache. All weights stay frozen. The native control is the same target reading the full document itself.

Each synthetic manifest lists six depots. Only the North depot’s ID changes between two versions of a manifest. Both models get the same question. IDs share one ASCII format, and the two boundary groups have the same templates, distractors and record positions. We measure the actual character offsets of the two tokenizers within the full document. The aligned group has identical internal boundaries. The mismatched group has at least one difference. IDs themselves differ between groups, so this is a comparison by mismatch, not a causal estimate of tokenization alone.

The primary score is whether the full stripped answer equals the reference, including capitalization and hyphens. A secondary score accepts surrounding prose if it contains exactly one well-formed ID and that ID is correct. A paired score requires correct responses to both versions of the fact. Per-case JSON includes the original document, expected answer, both model outputs and boundary offsets.

## Reproduce

Use a dedicated Linux CUDA node and a new directory at ~/kv-crosswalk. This setup uses a project-private Python environment and caches. The upstream translator and model snapshots are pinned. The evaluation uses the Hugging Face engine and eager translator. Package installation and weight download require network access. The benchmark itself can run offline.

    mkdir -p vendor logs results .cache bin
    git clone https://github.com/b10-tv/speculative-encoding.git vendor/speculative-encoding
    git -C vendor/speculative-encoding checkout 8521061a90e6607ee4faa3f07a8a47210ab1bc39
    bash bin/setup
    source env.sh
    .venv/bin/python bin/fetch.py
    ./bin/run --pairs 2 --seed 41 --out results/smoke
    ./bin/run --pairs 40 --seed 73 --out results/pilot

The smoke test contains eight documents. The main pilot contains 160 documents (40 pairs in each of two groups). Rerunning with the same arguments resumes from completed rows. A per-project file lock prevents duplicate benchmark jobs. The benchmark checks for other compute processes on GPU 0 before loading models and between documents. If it stops because the GPU is busy, resume after it is free.

Read results/pilot/summary.json for live counts and cases.jsonl for individual outputs. The timer includes both control runs and benchmarking overhead. It is not a serving-speed measurement.

## Sources

- [Released implementation](https://github.com/b10-tv/speculative-encoding)
- [Translator weights](https://huggingface.co/RampPublic/speculative-encoding)
- [Many-to-many research report](https://labs.ramp.com/research/speculative-encoding-many-to-many-cache-translation/)
- [OneTriangle’s cross-family work](https://onetriangle.ai/blog/cross-family-cache-memory)

The benchmark source is MIT-licensed. The model weights and upstream implementation remain under their respective licenses.
