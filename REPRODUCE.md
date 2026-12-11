# Reproducing KV Crosswalk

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

To regenerate the three-page brief from the released numbers, install ReportLab in a document environment and run `python -m direct.brief evidence kv-crosswalk-brief.pdf`.
