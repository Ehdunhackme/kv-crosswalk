# Reproducing KV Crosswalk

[Project layout and earlier studies](docs/README.md)

## Audit the shipped measurements

From the top of the source archive, run the following commands with Python 3.10 or newer. Reading the evidence requires only the Python standard library.

    python -m direct.report evidence
    python -m direct.verify_evidence evidence
    python -m unittest direct.test_alignment

The JSONL files contain per-case predictions. configs.json pins the model revisions, dataset checksums, seeds and device. The packet audit files record the receiver's model forward lengths and the direct comparison against the in-process cache.

## Run on a GPU

The measured setup used one NVIDIA H100 80 GB, Ubuntu 22.04, Python 3.12, PyTorch 2.11.0 with CUDA 13.0 and Transformers 5.23.0. Install Git, Python 3 and a compatible NVIDIA driver. Allow disk space for two public base checkpoints and several GB for fitted maps. The setup script pins the upstream model utilities and fetches the two base models. It keeps dependencies and downloads inside this checkout.

    bash bin/prepare-direct
    source env.sh
    .venv/bin/python -m unittest direct.test_alignment direct.test_gate direct.test_fold

After setup, the GPU commands below can run offline. Each command takes an exclusive lock within the checkout and checks GPU 0 for another compute process at stage or document boundaries. Finished case files are written atomically.

    bin/kvx pilot --out results/direct-01
    bin/kvx check --out results/direct-01
    for direction in forward reverse; do
      run=results/direct-$direction
      bin/kvx study --direction "$direction" --out "$run"
      bin/kvx repair --direction "$direction" --fit "$run/adapter.pt" --out "results/repair-$direction"
      bin/kvx recolor --direction "$direction" --fit "$run/adapter.pt" --out "results/recolor-$direction"
      bin/kvx demo --direction "$direction" --fit-dir "$run" --out "results/demo-$direction"
      bin/kvx demo --corrected --direction "$direction" --fit-dir "results/recolor-$direction" --out "results/deploy-$direction"
      bin/kvx replicate --direction "$direction" --fit "$run/adapter.pt" --corrections "results/recolor-$direction/corrections.pt" --out "results/replicate-$direction"
    done
    python -m direct.export --runs results --out reproduced-evidence
    python -m direct.report reproduced-evidence

Forward maps Ministral 3 8B to Qwen3 14B. Reverse maps Qwen3 14B to Ministral 3 8B. The studies fit a separate checkpoint in each direction. Greedy decoding is deterministic within the audited stack. Kernel choices and precision can affect near-tied outputs on other systems.

## Use a fitted adapter

The fitted learned-gate adapters use the safetensors format. Substitute the path to a downloaded adapter or use `results/deploy-forward/key-corrected.safetensors` from the demo. Prepare a UTF-8 document whose tokenizer offsets form an exact partition. The export stores receiver rotary tables for up to 4,096 document tokens. Accuracy was measured on the shorter contexts recorded in the evidence.

    bin/kvx handoff pack --adapter forward-key-corrected.safetensors --document examples/manifest.txt --out manifest-cache.safetensors
    bin/kvx handoff answer --cache manifest-cache.safetensors --question "What is the confirmation ID for the North depot? Reply with only the exact ID, preserving the case and hyphens."

The sender loads the source language model and the target tokenizer. Its adapter contains the fixed target chat-header cache, rotary coefficients and trained map. The receiver loads only its target model and the target tokenizer. Its data inputs are the KV packet and the question. Packet metadata names the receiver and revision. A packet is a representation of the document and should have the same confidentiality as its source.

To export a different already-fitted baseline, run:

    bin/kvx handoff export --direction forward --fit results/direct-forward/adapter.pt --method pool --out pool.safetensors

The offline native-repair conditions are intentionally confined to the research runner. Mapping timers in the evidence cover the eager mapping operation on this GPU. They exclude tokenization, network transport, startup and decoding. They cannot establish a serving speedup.

To regenerate the three-page brief from the released numbers, install ReportLab in a document environment and run `python -m direct.brief evidence docs/kv-crosswalk-brief.pdf`.

## Reproduce the adapter improvement experiments

After running the original calibration and key correction, the following commands refit the expanded and lexical adapters, evaluate a second ID seed with frozen weights, and train the answer-supervised update. The answer-fit experiment can also run directly after the original key correction. Keep separate output folders per direction and method.

    for d in forward reverse; do
      bin/kvx coverage --direction "$d" --reference "results/recolor-$d/corrections.pt" --out "results/coverage-$d"
      bin/kvx lexical_study --direction "$d" --reference "results/coverage-$d/adapter.pt" --out "results/lexical-$d"
      bin/kvx lexical_study --direction "$d" --reference "results/coverage-$d/adapter.pt" --frozen-from "results/lexical-$d" --out "results/lexical-rep-$d"
      bin/kvx answer_fit --direction "$d" --source-fit "results/recolor-$d/corrections.pt" --out "results/answer-fit-$d"
      python -m direct.coverage_export --mode tuned --study "results/answer-fit-$d" --reference "results/deploy-$d/key-corrected.safetensors" --out "results/answer-fit-$d/answer-tuned.safetensors"
      bin/kvx demo --direction "$d" --fit-dir "results/answer-fit-$d" --adapter "results/answer-fit-$d/answer-tuned.safetensors" --out "results/answer-deploy-$d"
    done

Run the evidence exporters with `python -m direct.coverage_release` followed by `python -m direct.answer_release`. To audit the raw generations in the source archive on a CPU and rebuild the follow-up report:

    python -m direct.coverage_release --audit-only
    python -m direct.answer_release --audit-only
    python -m direct.improvement_report evidence docs/IMPROVEMENTS.md

To try either tuned weight file, use the same sender and receiver commands above and substitute the corresponding answer-tuned safetensors path.

## Exact-ID precision study

Start from the completed lexical and 384-update answer studies above. For each direction, train and score the new adapter, export its portable weights and audit a separate sender/receiver run.

    for d in forward reverse; do
      bin/kvx precision --direction "$d" --out "results/precision-$d"
      python -m direct.coverage_export --study "results/precision-$d" --mode precision --reference "results/deploy-$d/key-corrected.safetensors" --out "results/precision-$d/lexical-tuned.safetensors"
      bin/kvx demo --direction "$d" --fit-dir "results/precision-$d" --adapter "results/precision-$d/lexical-tuned.safetensors" --out "results/precision-deploy-$d"
    done

Run `python -m direct.precision_report` after both evaluations. To audit the packaged predictions and report with the Python standard library, use `python -m direct.precision_report --audit`.

The new weights plug into the existing handoff commands. For ID questions, the sender may optionally check a returned answer against the IDs in its retained document. The spelling policy can fix a unique one-character neighbor. Native-on-miss passes the document to a fresh native receiver only when the answer is absent from the document. Use the same source document used to prepare the cache. Each wrapper invocation launches fresh models and is intended to reproduce functionality.

    bin/kvx guarded_answer check --cache manifest-cache.safetensors --document examples/manifest.txt --question "What is the confirmation ID for the North depot? Reply with only the exact ID, preserving the case and hyphens." --policy spelling
    bin/kvx guarded_answer check --cache manifest-cache.safetensors --document examples/manifest.txt --question "What is the confirmation ID for the North depot? Reply with only the exact ID, preserving the case and hyphens." --policy native-on-miss

## Forward near-miss refinement

After the precision study, run the single predeclared smaller-to-larger follow-up. It trains once on fresh counterfactual records, then evaluates two independent seeds, a changed layout and new passage questions.

    bin/kvx contrast --out results/contrast-forward
    python -m direct.coverage_export --mode contrast --study results/contrast-forward --reference results/deploy-forward/key-corrected.safetensors --out results/contrast-forward/near-miss.safetensors
    bin/kvx demo --direction forward --fit-dir results/contrast-forward --adapter results/contrast-forward/near-miss.safetensors --out results/contrast-deploy-forward
    python -m direct.contrast_report

With the packaged predictions, `python -m direct.contrast_report --audit` verifies the complete follow-up using the standard library.

To run the optional native-on-miss policy on all 288 ID prompts with the exported forward adapter, generate the prompt-only input, run the receiver and conditional fallback, then score the generated strings against the held-out references. The verifier checks the route decisions and full outputs for every case.

    python -m direct.live_audit prompts
    bin/kvx live_routes --adapter results/contrast-forward/near-miss.safetensors --prompts results/contrast-live/prompts.jsonl --out results/contrast-live/rows
    python -m direct.live_audit release
    python -m direct.contrast_report

To verify the live results from the archive on a CPU, run `python -m direct.live_audit audit`.

## Public benchmarks and README figures

The public benchmark requires the final forward near-miss safetensors file. The source archive carries the predictions, timing observations and rendered figures. From the repository root, audit all public scores and paired intervals using a regular Python interpreter:

    python -m bench.report --audit

To regenerate the inputs and run the GPU benchmark, prepare the pinned models as above. Install the plotting and parquet-reader dependencies inside the project cache, then download the upstream evaluation data. The model and benchmark download steps require network access.

    bash bin/prepare-direct
    source env.sh
    .tools/bin/uv pip install --target .cache/bench-tools --python .venv/bin/python 'pyarrow==19.0.1' 'matplotlib==3.10.3'
    python -m bench.fetch
    bin/public-bench data
    bin/public-bench run --adapter /path/to/forward-near-miss.safetensors
    bin/public-bench choices --adapter /path/to/forward-near-miss.safetensors
    bin/public-bench report
    bin/public-bench plot

The data-preparation step checks both tokenizers' offsets. The runner checks the adapter hash and refuses to combine differing run configurations. The GPU benchmark writes one result per item and can resume in its original output folder. The timing suite rewarms each length. Run `python -m bench.report --audit` to verify the packaged scores again. The benchmark methods, sample exclusions and latency boundaries are in [BENCHMARKS.md](BENCHMARKS.md).

To repeat the full-document overlap check against the adapter’s calibration and training examples after reconstructing the evaluation inputs, run `HF_HUB_OFFLINE=1 python -m bench.overlap` inside the prepared project environment.

## Expanded bidirectional study

The complete-split study has a separate [research guide](research/README.md), [fixed protocol](research/protocol.md) and [experiment ledger](research/EXPERIMENTS.md). Its manifests and outputs live under `.cache/research-v2` and `results/research-v2`; they do not replace the original 430-question evidence. The guide records the source revision needed to resume completed fits. New source hashes require a new run name.

The redesigned historical figures use the unchanged released summary:

```bash
source env.sh
PYTHONPATH=".cache/bench-tools:$PYTHONPATH" .venv/bin/python -m research.plot \
  --summary evidence/public-bench/summary.json --out figures
```

Each copying pilot keeps its fit, portable export, UUID generation check and natural-question check in one GPU lease. The base language models remain frozen:

```bash
bin/research-v2 copy_study --direction forward --run group-copy-pilot --mode group
bin/research-v2 copy_study --direction forward --run joint-copy-pilot --mode joint
bin/research-v2 copy_study --direction forward --run identity-copy-pilot --mode identity
```

These are development experiments with 128 updates. They are not complete public benchmark runs. The pilot checkpoint is selected by the fixed mixture of natural and independently generated copying loss cases. Its UUID answer check uses the original development generation budget; the final RULER protocol uses 512 tokens.

For the baseline native-key/value diagnosis and its figure:

```bash
bin/research-v2 oracle_copy --direction forward \
  --adapter results/research-v2/prenorm-kl-01/forward/best.safetensors \
  --out results/research-v2/prenorm-kl-01/forward/oracle-copy
PYTHONPATH=".cache/bench-tools:$PYTHONPATH" .venv/bin/python -m research.plot_copy_diagnostic \
  --run results/research-v2/prenorm-kl-01 --directions forward
```

The native substitutions require full receiver prefill. Their answer scores are diagnostic controls and must not be combined with a fast mapper's timing to claim a quality-versus-speed result.

The stronger copying study retains the full 224-question private synthetic suite and fixes the generation allowance at 512 tokens. Use new run folders when changing training settings. To extend the completed forward pilot without discarding its optimizer or repeating its first 128 updates:

```bash
python -m research.extend_fit --source results/research-v2/joint-copy-pilot/forward \
  --run joint-copy-768 --steps 768
for direction in forward reverse; do
  bin/research-v2 copy_study --direction "$direction" --run joint-copy-768 \
    --mode joint --steps 768 --full-development \
    --manifest .cache/research-v2/synthetic-dev-chat512/manifest.jsonl
done
bin/research-v2 copy_study --direction forward --run group6-copy-pilot --mode group --support 6
```

The reverse fit starts from its own ridge map. The six-layer separate-K/V control matches the three-layer joint model's contextual input width. It uses the original 128-update pilot budget.

Generate the broader private natural manifest with `python -m research.natural_development`. It selects 256 SQuAD questions across 41 held-out articles and all 56 QuALITY questions across 14 held-out articles, with no length exclusions. It overlaps earlier private checks and remains development data. Evaluate with `--manifest .cache/research-v2/natural-development.jsonl`, `--matmul-precision high` and `--source-chunk 0` in a new output folder. Native reuse requires matching manifest and inference-protocol hashes.

The independent adaptation of OneTriangle's public recipe has its own specification and uses frozen base models:

```bash
for direction in forward reverse; do
  bin/research-v2 reference_fit --direction "$direction"
  bin/research-v2 portable export --direction "$direction" \
    --adapter "results/research-v2/described-reference-01/$direction/best.safetensors" \
    --out "results/research-v2/described-reference-01/$direction/portable.safetensors"
done
```

This uses uncentered absolute-regularization ridge, rank-16 residuals, eight documents per update and natural-continuation KL. See [the experiment ledger](research/EXPERIMENTS.md#described-method-reference) for implementation choices that differ from or are absent in the public description. Never label these checkpoints as OneTriangle's released model.

To validate direct group reduction against cumulative-sum pooling on a fitted adapter:

```bash
bin/research-v2 segment_control --direction forward \
  --adapter results/research-v2/joint-copy-pilot/forward/portable.safetensors \
  --out results/research-v2/joint-copy-pilot/forward/segment-control
```

This command compares 64 private natural answers, next-token logits on the longest document in each public task, and four measured timing cases per length at 4k and 16k. It is a diagnostic; final timings use 16 cases per length. Segmented reduction and cumulative-sum pooling can round differently, so quality must be measured with the backend used for the latency claim.

Regenerate the matched-pilot and bidirectional mechanism figures with:

```bash
PYTHONPATH=".cache/bench-tools:$PYTHONPATH" .venv/bin/python -m research.plot_pilots
PYTHONPATH=".cache/bench-tools:$PYTHONPATH" .venv/bin/python -m research.plot_copy_diagnostic \
  --run results/research-v2/prenorm-kl-01
```

For the figure including the equal-capacity six-layer control, add `--capacity-control` to `research.plot_pilots`.

The direct-reduction backend has separate commands and output directories. It reuses the standard evaluator's scoring and decoding while recording its own source hashes in `backend-spec.json`:

```bash
python -m research.worker --backend segments --direction forward \
  --adapter results/research-v2/joint-copy-768/forward/portable.safetensors \
  --manifest .cache/research-v2/natural-development.jsonl \
  --out results/research-v2/joint-copy-768/forward/segmented-natural-development \
  --reuse-native results/research-v2/joint-copy-768/forward/natural-development \
  --source-chunk 0 --matmul-precision high
bin/research-v2 segmented_timing --direction forward \
  --adapter results/research-v2/joint-copy-768/forward/portable.safetensors \
  --out results/research-v2/joint-copy-768/forward/segmented-timing \
  --source-chunk 0 --matmul-precision high
```

`python -m research.segmented_study --direction forward --run joint-copy-768` waits for the original private evaluations, then runs sender/receiver validation, numerical controls, all private synthetic and natural questions, and the full timing grid. Use `--direction reverse` for the other adapter. The reference fit uses `--run described-reference-01 --copy-reference copy-development-512`. These orchestration processes wait without an elapsed-time cutoff and acquire the GPU lock only for child experiments. A failed experiment stops its sequence with the failure in its log; completed cases remain available for an unchanged resume.

To create a source-only packet with a validated segmented adapter and answer in a separate receiver process:

```bash
bin/research-v2 segmented_pack \
  --adapter results/research-v2/joint-copy-768/forward/portable.safetensors \
  --document examples/manifest.txt --out manifest-cache.safetensors \
  --source-chunk 0 --matmul-precision high
bin/kvx handoff answer --cache manifest-cache.safetensors \
  --question "What is the confirmation ID for the North depot? Reply with only the exact ID, preserving the case and hyphens."
```

The packer loads the sender model and receiver tokenizer, plus the receiver geometry stored in the adapter. The answer process loads only the receiver model. Packet metadata identifies segmented pooling; a separate backend record hashes its code and packet. The original `portable pack` command remains available for the cumulative-sum path.

After selecting the method and execution backend from completed private evidence, `research.full_study` runs all four public splits and all 39 RULER task/length cells for the candidate and described reference in both directions. It reuses native outputs only with matching inference settings, audits every case, produces subgroup reports and paired method comparisons, and renders the final figures. This sequence has no task/sample limit option.

```bash
python -m research.full_study --candidate-run joint-copy-768 \
  --reference-run described-reference-01 --backend segments \
  --selection results/research-v2/selection.json \
  --out results/research-v2/final-study --dry-run
```

The dry run verifies all manifest and subgroup counts but launches no model evaluation. An actual run requires a selection record naming `candidate_run`, `reference_run`, `backend`, and `private_evidence_sha256` (a mapping from completed private evidence paths to their SHA-256 hashes). Remove `--dry-run` only after recording that decision. The segmented path also requires both methods' completed private backend studies. Final plotting checks that mapped accuracy and timing use the same checkpoint and backend. Native timing retains the separate full-prompt boundary documented in [METHOD.md](research/METHOD.md#native-repair-and-serving-costs).

To make that decision automatically and launch the selected run after the private jobs complete, use the following command once from the project environment.

```bash
PYTHONPATH=".cache/bench-tools:$PYTHONPATH" .venv/bin/python -u -m research.launch_study --wait --launch
```

The [selection rule](research/protocol.md#runtime-selection-before-public-evaluation) uses private data only. The launcher holds a process lock to prevent duplicate runs. It can wait while other jobs use the GPU. The primary study expects full native controls in `results/research-v2/native-public` and `results/research-v2/native-ruler`. A complete result includes scores for every case, subgroup tables, paired method differences and a separate retrieval audit per direction.
