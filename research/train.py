import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import shutil
import time

import torch
from torch.nn import functional as F
from speculative_encoding import prompts
from speculative_encoding.models import CATALOG
from speculative_encoding.encode import cache_from_prefix

from common import gpu_idle_for_us, write_json
from direct.handoff import save_packet
from direct.pilot import Ridge, rope
from research.runtime import Transfer, prefill, tokenize
from research.execution import ExecutionTransfer


def clip(text, tokenizer, limit):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if len(encoded['input_ids']) <= limit:
        return text
    return text[:encoded['offset_mapping'][limit - 1][1]]


def balanced(rows):
    short = [r for r in rows if r['origin'] == 'squad-train']
    long = [r for r in rows if r['origin'] == 'quality-train']
    return [pool[index % len(pool)] for index in range(max(len(short), len(long))) for pool in (short, long)]


def initialize(runner, rows, path, count, support, normalization='pre_norm', alignment='group', token_identity=False,
               calibration_copy_every=0, joint_kv=False):
    if path.exists():
        runner.adapter(path)
        return
    device = runner.src.device
    layers = len(runner.dst.layers)
    source_layers = len(runner.src.layers)
    mapping = []
    for layer in range(layers):
        center = round(layer * (source_layers - 1) / (layers - 1))
        start = max(0, min(center - support // 2, source_layers - support))
        mapping.append(list(range(start, start + support)))
    runner.meta = dict(format='kv-crosswalk-adapter-v2', source=runner.source_name,
                       target=runner.target_name, method='group', key_normalization=normalization,
                       source_revision=CATALOG[runner.source_name].revision,
                       target_revision=CATALOG[runner.target_name].revision)
    if alignment != 'group':
        runner.meta['alignment'] = alignment
    if token_identity:
        runner.meta['token_identity'] = 'receiver_first_layer'
    if joint_kv:
        runner.meta['joint_kv'] = 'true'
    runner.weights = dict(layer_support=torch.tensor(mapping, device=device),
                          theta=torch.zeros(layers * 2, 6, device=device), header=runner.header)
    stats = []
    for index, row in enumerate(balanced(rows)[:count]):
        gpu_idle_for_us()
        text = row['doc']
        if calibration_copy_every and (index + index // calibration_copy_every + 1) % calibration_copy_every == 0:
            from research.copy_curriculum import example as copy_example
            text, _, _ = copy_example(runner, index, seed_offset=1_000_000)
        text = clip(text, runner.tt, (512, 1024, 2048, 4096)[index % 4])
        target_ids, spans = tokenize(runner.tt, text)
        cache, source_spans = runner.source_cache(text)
        native = prefill(runner.dst, runner.th + target_ids, capture_pre_norm=normalization == 'pre_norm')
        # Uniformly sample positions for the fit while retaining long-prefix states.
        positions = torch.linspace(0, len(spans) - 1, min(192, len(spans)), device=device).long().unique()
        for layer in range(layers):
            features = runner.features(cache, source_spans, spans, layer)[:, positions]
            stored = native.layers[layer]
            if layer in native.pre_norm_keys:
                keys = native.pre_norm_keys[layer][:, len(runner.th):].float()
            else:
                keys = stored.keys[0, :, len(runner.th):].transpose(0, 1).float()[None]
                keys = rope(runner.dst, keys, len(runner.th), True)
            values = stored.values[0, :, len(runner.th):].transpose(0, 1).float()[None]
            targets = torch.cat((keys, values), 0).flatten(2)[:, positions]
            if index == 0:
                stats.append(Ridge(2, features.shape[-1], targets.shape[-1], device))
            stats[layer].add(features, targets)
        del cache, native
        if (index + 1) % 16 == 0:
            print('RIDGE', index + 1, count, flush=True)
    maps = [stat.solve() for stat in stats]
    runner.weights['w'] = torch.cat([weight for weight, _ in maps])
    runner.weights['b'] = torch.cat([bias for _, bias in maps])
    save_packet(path, runner.weights, runner.meta)


def example(runner, rows, step):
    rng = random.Random(20261212 + step)
    row = rows[(step // 2 + 97 * (step % 2)) % len(rows)]
    goal = (256, 512, 1024, 2048, 4096, 8192)[(step // 2) % 6]
    text = clip(row['doc'], runner.tt, goal)
    if step % 2:
        # Unrelated natural paragraphs provide length variation without repeating
        # the evidence paragraph or reading an evaluation document.
        pieces = [text]
        while len(runner.tt.encode('\n\n'.join(pieces), add_special_tokens=False)) < goal:
            other = rng.choice(rows)
            if other['doc'] not in pieces:
                pieces.append(other['doc'])
        rng.shuffle(pieces)
        text = clip('\n\n'.join(pieces), runner.tt, goal)
        ids = runner.tt.encode(text, add_special_tokens=False)
        split = max(32, len(ids) - min(96, len(ids) // 4))
        offsets = runner.tt(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
        boundary = offsets[split - 1][1]
        prefix = text[:boundary]
        continuation = runner.tt.encode(text[boundary:], add_special_tokens=False)[:96]
        return prefix, continuation, 0
    text = clip(row['doc'], runner.tt, 12288)
    question = prompts.render_question(runner.tt, row['question'], model=runner.target_name,
                                        metric='free', max_tokens=128, sampling={'temperature': 0.0})
    continuation = list(question.after_ids) + runner.tt.encode(row['answer'], add_special_tokens=False)
    continuation.append(runner.tt.eos_token_id)
    # Score the answer and a short section of the instruction boundary.
    return text, continuation, max(0, len(question.after_ids) - 12)


def prepare(runner, text, sequence, first):
    with torch.no_grad():
        ids, spans = tokenize(runner.tt, text)
        native = prefill(runner.dst, runner.th + ids)
        n = len(runner.th) + len(ids)
        seq = torch.tensor(sequence, device=runner.dst.device)
        positions = torch.arange(n, n + len(seq), device=seq.device)
        hidden = runner.dst.forward(seq, positions, native)
        teacher_logp = runner.dst.logits(hidden[first:]).float().log_softmax(-1)
        del native, hidden
        cache, source_spans = runner.source_cache(text)
        features, base = [], []
        for layer in range(len(runner.dst.layers)):
            f = runner.features(cache, source_spans, spans, layer)
            stream = 2 * layer
            base.append(f @ runner.weights['w'][stream:stream + 2] + runner.weights['b'][stream:stream + 2])
            features.append(f.to(torch.bfloat16))
        del cache
    return features, base, teacher_logp, seq, positions


def development_example(runner, rows, index, copy_every):
    if copy_every and (index + 1) % copy_every == 0:
        from research.copy_curriculum import example as copy_example
        return copy_example(runner, index, seed_offset=10_000_000)
    return example(runner, rows, index)


def loss_for(runner, prepared, a, b, first):
    features, base, teacher_logp, seq, positions = prepared
    payload = []
    for layer, (f, initial) in enumerate(zip(features, base)):
        stream = 2 * layer
        update = (f @ a[stream:stream + 2].to(f.dtype)).float() @ b[stream:stream + 2]
        y = (initial + update).reshape(2, f.shape[1], *runner.header.shape[-2:])
        key = runner.normalize_keys(y[0], layer)
        key = rope(runner.dst, key[None], len(runner.th), False)[0]
        payload.append(torch.stack((key, y[1])).to(runner.dst.dtype))
    prefix = torch.cat((runner.header, torch.stack(payload)), dim=2)
    hidden = runner.dst.forward(seq, positions, cache_from_prefix(runner.dst, prefix))
    student_logp = runner.dst.logits(hidden[first:]).float().log_softmax(-1)
    return F.kl_div(student_logp, teacher_logp, log_target=True, reduction='batchmean')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    parser.add_argument('--steps', type=int, default=1024)
    parser.add_argument('--calibration', type=int, default=128)
    parser.add_argument('--support', type=int, default=3)
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--run', default='group-kl-01')
    parser.add_argument('--learning-rate', type=float, default=0.00001)
    parser.add_argument('--accumulate', type=int, default=4)
    parser.add_argument('--dev-cases', type=int, default=32)
    parser.add_argument('--normalization', choices=('receiver', 'pre_norm'), default='pre_norm')
    parser.add_argument('--alignment', choices=('group', 'overlap'), default='group')
    parser.add_argument('--token-identity', action='store_true')
    parser.add_argument('--joint-kv', action='store_true')
    parser.add_argument('--copy-every', type=int, default=0,
                        help='Replace every Nth training document with a generated identifier task')
    parser.add_argument('--dev-copy-every', type=int, default=0)
    parser.add_argument('--calibration-copy-every', type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(20261212)
    torch.set_float32_matmul_precision('high')
    out = Path('results/research-v2') / args.run / args.direction
    out.mkdir(exist_ok=True, parents=True)
    tracked = [Path(__file__), Path('research/runtime.py'), Path('.cache/research-v2/train.jsonl'),
               Path('.cache/research-v2/dev.jsonl'), Path('research/execution.py'),
               Path('research/fast_runtime.py'), Path('research/token_features.py'), Path('research/copy_curriculum.py')]
    hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in tracked}
    config = dict(vars(args), seed=20261212, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  sha256=hashes)
    if (out / 'config.json').exists() and json.loads((out / 'config.json').read_text()) != config:
        raise ValueError('Run configuration changed')
    write_json(out / 'config.json', config)
    train = [json.loads(line) for line in Path('.cache/research-v2/train.jsonl').open()]
    dev = [json.loads(line) for line in Path('.cache/research-v2/dev.jsonl').open()]
    if {r['article'] for r in train} & {r['article'] for r in dev}:
        raise ValueError('Article leakage')
    train, dev = balanced(train), balanced(dev)[:args.dev_cases]
    gpu_idle_for_us()
    with torch.no_grad():
        factory = ExecutionTransfer if args.alignment != 'group' or args.token_identity or args.joint_kv else Transfer
        runner = factory(args.direction)
        initialize(runner, train, out / 'ridge.safetensors', args.calibration, args.support,
                   args.normalization, args.alignment, args.token_identity, args.calibration_copy_every, args.joint_kv)
    w = runner.weights['w']
    a = torch.nn.Parameter(torch.randn(w.shape[0], w.shape[1], args.rank, device=w.device) / math.sqrt(w.shape[1]))
    b = torch.nn.Parameter(torch.zeros(w.shape[0], args.rank, w.shape[2], device=w.device))
    opt = torch.optim.AdamW([a, b], lr=args.learning_rate, weight_decay=0.0)
    start = 0
    best = float('inf')
    progress = out / 'resume.pt'
    if progress.exists():
        state = torch.load(progress, map_location=w.device, weights_only=True)
        with torch.no_grad():
            a.copy_(state['a'])
            b.copy_(state['b'])
        opt.load_state_dict(state['optimizer'])
        start, best = state['step'], state['best']
    else:
        with torch.no_grad():
            losses = []
            for index in range(len(dev)):
                doc, seq, begin = development_example(runner, dev, index, args.dev_copy_every)
                prepared = prepare(runner, doc, seq, begin)
                losses.append(float(loss_for(runner, prepared, a, b, begin)))
                del prepared
        best = sum(losses) / len(losses)
        shutil.copyfile(out / 'ridge.safetensors', out / 'best.safetensors')
        write_json(out / 'dev-0000.json', dict(kl=best, per_case=losses, selected=True))
        print('INITIAL DEVELOPMENT', round(best, 4), flush=True)
    for step in range(start, args.steps):
        gpu_idle_for_us()
        began = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        values, lengths = [], []
        for micro in range(args.accumulate):
            index = step * args.accumulate + micro
            if args.copy_every and (index + 1) % args.copy_every == 0:
                from research.copy_curriculum import example as copy_example
                text, sequence, first = copy_example(runner, index)
            else:
                text, sequence, first = example(runner, train, index)
            prepared = prepare(runner, text, sequence, first)
            loss = loss_for(runner, prepared, a, b, first) / args.accumulate
            loss.backward()
            values.append(float(loss.detach()) * args.accumulate)
            lengths.append(prepared[-1][0].item())
            del prepared, loss
        norm = torch.nn.utils.clip_grad_norm_([a, b], 1.0, error_if_nonfinite=True)
        if step == 0 and float(norm) == 0:
            raise RuntimeError('Missing gradient')
        opt.param_groups[0]['lr'] = args.learning_rate * min(1.0, (step + 1) / 32)
        opt.step()
        value = sum(values) / len(values)
        n = max(lengths)
        with (out / 'training.jsonl').open('a') as file:
            file.write(json.dumps(dict(step=step + 1, kl=value, prefix_tokens=n,
                                      prefix_lengths=lengths, per_document_kl=values,
                                      seconds=time.perf_counter() - began, gradient_norm=float(norm))) + '\n')
        print('TRAIN', step + 1, 'KL', round(value, 4), 'tokens', n, flush=True)
        if (step + 1) % 64 == 0 or step + 1 == args.steps:
            with torch.no_grad():
                losses = []
                for index in range(len(dev)):
                    doc, seq, begin = development_example(runner, dev, index, args.dev_copy_every)
                    prepared = prepare(runner, doc, seq, begin)
                    losses.append(float(loss_for(runner, prepared, a, b, begin)))
                    del prepared
                metric = sum(losses) / len(losses)
                improved = metric < best
                if improved:
                    best = metric
                    tensors = dict(runner.weights, w=w + a @ b)
                    save_packet(out / 'best.safetensors', tensors, dict(runner.meta, training_steps=str(step + 1)))
                    del tensors
                write_json(out / f'dev-{step + 1:04}.json', dict(kl=metric, per_case=losses, selected=improved))
            state = dict(a=a.detach(), b=b.detach(), optimizer=opt.state_dict(), step=step + 1, best=best)
            torch.save(state, progress.with_suffix('.tmp'))
            progress.with_suffix('.tmp').replace(progress)
            print('DEVELOPMENT', step + 1, round(metric, 4), 'best', round(best, 4), flush=True)
    write_json(out / 'complete.json', dict(steps=args.steps, best_dev_kl=best))
    print('COMPLETE', args.direction, flush=True)


if __name__ == '__main__':
    main()
