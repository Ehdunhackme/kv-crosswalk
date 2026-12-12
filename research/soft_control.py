"""Short held-out probe of the attention objective and mapping latency."""
import argparse
import random
from pathlib import Path

import torch
from speculative_encoding import prompts

from common import gpu_idle_for_us, write_json
from research.attention_fit import registry
from research.checkpoint_archive import digest
from research.quick import now
from research.runtime import prefill
from research.soft_alignment import query_probes, attention_loss
from research.soft_transfer import SoftTransfer


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=['forward', 'reverse'], required=True)
    parser.add_argument('--run', default='soft-v3')
    args = parser.parse_args()
    model = SoftTransfer(args.direction, args.run)
    runner = model.runner
    dst = runner.dst
    depth = len(dst.layers)
    layers = [depth//4, depth//2, 3*depth//4, depth-1]
    h = len(runner.th)
    results = []
    for i in range(5):
        gpu_idle_for_us()
        text, question, value = registry(runner.tt, 1_000_000 + i, 16384)
        ids = runner.tt.encode(text, add_special_tokens=False)
        prompt = prompts.render_question(runner.tt, question, model=runner.target_name,
                                         metric='free', max_tokens=128, sampling={'temperature': 0.0})
        after = list(prompt.after_ids)
        suffix = after + runner.tt.encode(value, add_special_tokens=False)
        select = [len(after)-1] + list(range(len(after), len(suffix), 6))
        teacher = prefill(dst, runner.th + ids, chunk=2048)
        q = query_probes(dst, teacher, suffix, h+len(ids), layers, select)
        native = {j: tuple(x[0,:,h:h+len(ids)].transpose(0,1).contiguous()
                           for x in (teacher.layers[j].keys,teacher.layers[j].values)) for j in layers}
        del teacher
        row = dict(seed_index=1_000_000+i, target_tokens=len(ids))
        methods = ['joint', 'soft_torch', 'soft_triton']
        random.Random(838+i).shuffle(methods)
        for method in methods:
            start = now()
            if method == 'joint':
                prefix = runner.mapped(text)
            else:
                prefix = model.mapped(text, fused=method=='soft_triton')[0]
            milliseconds = 1000*(now()-start)
            losses = [torch.stack(attention_loss(q[j], *native[j], prefix[j,0,h:].float(),
                                                 prefix[j,1,h:].float())) for j in layers]
            kl, context = torch.stack(losses).mean(0).tolist()
            row[method] = dict(prefix_ms=milliseconds, attention_kl=kl, relative_context_mse=context)
            del prefix
        del q, native
        if i:
            results.append(row)
            print(row, flush=True)
    write_json(model.folder/'control.json', dict(rows=results, layers=layers,
               code=digest(Path(__file__)), adapter=digest(model.folder/'alignment.safetensors'),
               timing='Host text through translated prefix, including sender prefill. No question, repair, decoding, disk or network. One warmup, four synthetic registries.'))


if __name__=='__main__':
    main()
