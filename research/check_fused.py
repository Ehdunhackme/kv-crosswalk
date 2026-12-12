"""One-layer GPU correctness check and microbenchmark, excluding model loading."""
from pathlib import Path
from statistics import median
import time

import torch
from common import write_json,gpu_idle_for_us
from research.fused_map import project


def main():
    gpu_idle_for_us()
    torch.manual_seed(4343)
    results = []
    for n in (1,73,4096,16384):
        x = torch.randn(n,6144,device='cuda',dtype=torch.bfloat16)
        w = torch.randn(2,6144,1024,device='cuda',dtype=torch.bfloat16)*.012
        bias = torch.randn(2,1,1024,device='cuda')*.1
        angle = torch.randn(n,128,device='cuda')
        for norm in (None, torch.rand(128,device='cuda',dtype=torch.bfloat16)):
            args=x,w,bias,angle.cos().bfloat16(),angle.sin().bfloat16(),norm
            ref = project(*args,fused=False)
            actual = project(*args)
            diff = (ref.float()-actual.float()).norm()/ref.float().norm()
            if not float(diff)<.001:
                raise ValueError(f'Kernel error {diff}')
            trials = {True:[],False:[]}
            for i in range(13):
                for use in (bool(i%2),not bool(i%2)):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    project(*args,fused=use)
                    torch.cuda.synchronize()
                    if i>=3:
                        trials[use].append(1000*(time.perf_counter()-start))
            row = dict(tokens=n,norm=norm is not None,relative_l2=float(diff),
                       torch_ms=median(trials[False]),triton_ms=median(trials[True]))
            print(row,flush=True)
            results.append(row)
    write_json(Path('results/research-v2/soft-v3/kernel.json'),results)


if __name__=='__main__':
    main()
