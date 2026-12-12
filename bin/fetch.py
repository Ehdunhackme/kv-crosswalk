from huggingface_hub import snapshot_download
from speculative_encoding import checkpoints
from speculative_encoding.models import CATALOG

for name in ["ministral3-8b", "qwen3-14b"]:
    spec = CATALOG[name]
    print(f"Downloading {name} at {spec.revision}", flush=True)
    snapshot_download(spec.hf_id,revision=spec.revision, ignore_patterns=["consolidated*","*.bin","onnx/*","original/*","*.gguf"],max_workers=3)
checkpoint=checkpoints.resolve("ministral3-8b","qwen3-14b",ratios=[],revision="eec4d43036a15035817418be2e4591b8e42a06cf")
print(f"Ready: {checkpoint.checkpoint}",flush=True)
