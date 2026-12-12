"""Fetch version-pinned benchmark files into the project's cache."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen
from shutil import copyfileobj
import json

ROOT = Path(".cache/public-bench")
FILES = {
    "boolq.parquet": "https://huggingface.co/datasets/google/boolq/resolve/35b264d03638db9f4ce671b711558bf7ff0f80d5/data/validation-00000-of-00001.parquet",
    "hotpot.parquet": "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet",
    "quality.jsonl": "https://raw.githubusercontent.com/nyu-mll/quality/f84977c40dbfef70c9cab48037b7becfc8e45f73/data/v1.0.1/QuALITY.v1.0.1.htmlstripped.dev",
    "longbench.zip": "https://huggingface.co/datasets/zai-org/LongBench/resolve/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip",
}


def fetch(item):
    name, url = item
    dst = ROOT / name
    if not dst.is_file():
        tmp = dst.with_suffix(".part")
        with (
            urlopen(
                Request(url, headers={"User-Agent": "KV-Crosswalk-benchmark/1.0"}), timeout=100
            ) as src,
            tmp.open("wb") as f,
        ):
            copyfileobj(src, f)
        tmp.replace(dst)
    digest = sha256(dst.read_bytes()).hexdigest()
    print(name, digest, flush=True)
    return name, digest


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(4) as pool:
        hashes = dict(pool.map(fetch, FILES.items()))
    expected = Path("bench/data-hashes.json")
    if expected.exists() and json.loads(expected.read_text()) != hashes:
        raise ValueError("Dataset hashes differ from the published benchmark files")
    (ROOT / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
