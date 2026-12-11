import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

import torch
from huggingface_hub import snapshot_download
from speculative_encoding.api import SpeculativeEncoder
from speculative_encoding.models import CATALOG
from challenge import make_one_letter_cases
from corpus import make_cases, QUESTION

SOURCE, TARGET = "ministral3-8b", "qwen3-14b"
REV = "eec4d43036a15035817418be2e4591b8e42a06cf"
ID_PATTERN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{3}-[A-Z]{3}-[0-9]{2}(?![A-Za-z0-9])")


def gpu_idle_for_us():
    out = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],text=True)
    foreign = [s for s in out.splitlines() if s.strip().isdigit() and int(s.strip())!=os.getpid()]
    if foreign:
        raise RuntimeError(f"Other compute processes on GPU 0: {foreign}. Exiting at a resumable boundary.")


def write_json(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)


def score(text, answer):
    return {"text":text, "strict":text.strip()==answer, "unique_id":ID_PATTERN.findall(text)==[answer]}


def summary(rows, seconds, gpu_mib):
    groups={}
    for group in ["all","aligned","mismatched"]:
        rr=[r for r in rows if group=="all" or r["group"]==group]
        entries={}
        for arm in ["native","translated"]:
            pairs={}
            for row in rr:
                pairs.setdefault((row["pair"],row["group"]),[]).append(row[arm]["strict"])
            entries[arm]={"strict_correct":sum(r[arm]["strict"] for r in rr),
                          "unique_id_correct":sum(r[arm]["unique_id"] for r in rr),
                          "paired_both_strict":sum(len(p)==2 and all(p) for p in pairs.values()),
                          "complete_pairs":sum(len(p)==2 for p in pairs.values())}
        groups[group]={"cases":len(rr),**entries}
    return {"groups":groups,"invocation_seconds":round(seconds,2),"peak_allocated_gpu_mib":round(gpu_mib)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, required=True, help="pairs per boundary group (4 documents per pair count)")
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--suite", choices=("pilot", "one-letter"), default="pilot")
    args=parser.parse_args()
    if args.pairs<1: parser.error("positive --pairs required")
    torch.manual_seed(args.seed)
    gpu_idle_for_us()
    args.out.mkdir(parents=True,exist_ok=True)
    config={"source":SOURCE,"target":TARGET,"base_revisions":{key:CATALOG[key].revision for key in (SOURCE,TARGET)},
            "translator_revision":REV,"seed":args.seed,"pairs_per_group":args.pairs,"question":QUESTION,
            "device":torch.cuda.get_device_name(),"torch":str(torch.__version__),"level":0}
    if args.suite != "pilot":
        config["suite"] = args.suite
    config_path=args.out/"config.json"
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise RuntimeError("Run directory belongs to a different configuration.")
    write_json(config_path,config)
    log=args.out/"cases.jsonl"
    rows=[json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.exists() else []
    done={r["case"] for r in rows}
    if len(done)!=len(rows): raise RuntimeError("Duplicate case IDs in saved results.")
    start=time.monotonic()
    folder=Path(snapshot_download("RampPublic/speculative-encoding",revision=REV,local_files_only=True))/"translator"
    print("Loading frozen source, target and translator",flush=True)
    enc=SpeculativeEncoder.from_pretrained(folder,source=SOURCE,target=TARGET,device="cuda",level=0)
    generate = make_one_letter_cases if args.suite == "one-letter" else make_cases
    cases = generate(enc.source_tokenizer, enc.target_tokenizer, args.pairs, args.seed)
    if done and done == {case["case"] for case in cases}:
        print("COMPLETE", json.dumps(summary(rows, 0, 0)["groups"]["all"]), flush=True)
        return
    print(f"Dataset ready: {len(cases)} documents; {len(done)} already saved",flush=True)
    q=enc.question(QUESTION,metric="free",max_tokens=24,sampling={"temperature":0.0,"seed":args.seed})
    with log.open("a", buffering=1) as sink, torch.inference_mode():
        for case in cases:
            if case["case"] in done: continue
            gpu_idle_for_us()
            doc=enc.encode(case["document"], questions=[q])
            rec=dict(case)
            for arm in ("native","translated"):
                text=enc.answer_hf(doc.full,[q],native=arm=="native")[0]["text"]
                rec[arm]=score(text,case["answer"])
            sink.write(json.dumps(rec)+"\n")
            rows.append(rec)
            report=summary(rows,time.monotonic()-start,torch.cuda.max_memory_allocated()/2**20)
            write_json(args.out/"summary.json",report)
            print(f'{len(rows)}/{len(cases)} {case["case"]} native={rec["native"]["strict"]} translated={rec["translated"]["strict"]}',flush=True)
            del doc
    if len(rows)!=len(cases): raise RuntimeError("Incomplete run")
    print("COMPLETE",json.dumps(report["groups"]["all"]),flush=True)


if __name__=="__main__":
    main()
