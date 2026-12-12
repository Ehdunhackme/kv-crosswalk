"""Export receiver geometry so cache packing only loads the sender model."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from speculative_encoding import prompts
from speculative_encoding.models import CATALOG, load_model, load_tokenizer

from common import gpu_idle_for_us
from direct.handoff import read_packet, save_packet
from research.runtime import Transfer
from research.execution import ExecutionTransfer
from research.token_features import local_features


class Rotary(torch.nn.Module):
    def __init__(self, inverse_frequencies, scaling):
        super().__init__()
        self.register_buffer('inv_freq', inverse_frequencies)
        self.attention_scaling = scaling

    def forward(self, x, position_ids):
        frequencies = self.inv_freq[None, :, None].float() @ position_ids[:, None].float()
        frequencies = frequencies.transpose(1, 2)
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        return ((embedding.cos() * self.attention_scaling).to(x.dtype),
                (embedding.sin() * self.attention_scaling).to(x.dtype))


class KeyNorm(torch.nn.Module):
    def __init__(self, weight, epsilon):
        super().__init__()
        self.register_buffer('weight', weight)
        self.variance_epsilon = epsilon

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * (x.square().mean(-1, keepdim=True) + self.variance_epsilon).rsqrt()
        return self.weight * x.to(dtype)


def geometry(meta, tensors, device):
    data = json.loads(meta['receiver_geometry'])
    layers = []
    for index, epsilon in enumerate(data['norm_epsilon']):
        norm = None if epsilon is None else KeyNorm(tensors['target_norm'][index].to(device), epsilon)
        layers.append(SimpleNamespace(self_attn=SimpleNamespace(k_norm=norm)))
    rotary = Rotary(tensors['target_inv_freq'].to(device), data['attention_scaling'])
    return SimpleNamespace(layers=layers, decoder=SimpleNamespace(rotary_emb=rotary),
                           name=meta['target'], device=device, dtype=tensors['header'].dtype,
                           config=SimpleNamespace(max_position_embeddings=data['max_position_embeddings']))


class Sender(ExecutionTransfer):
    def __init__(self, path):
        meta, tensors = read_packet(path, 'kv-crosswalk-adapter-v2')
        if 'receiver_geometry' not in meta:
            raise ValueError('Run portable export before packing this training checkpoint')
        self.source_name, self.target_name = meta['source'], meta['target']
        for role in ('source', 'target'):
            if CATALOG[meta[role]].revision != meta[role + '_revision']:
                raise ValueError('Pinned model revision mismatch')
        self.src, self.st = load_model(self.source_name, device='cuda', check=False)
        self.tt = load_tokenizer(self.target_name)
        self.sh = self.st.encode(prompts.chat_layout(self.st, 'system').header, add_special_tokens=False)
        self.th = self.tt.encode(prompts.chat_layout(self.tt, 'system').header, add_special_tokens=False)
        self.meta = meta
        self.weights = {key: value.to(self.src.device) for key, value in tensors.items()}
        self.header = self.weights['header']
        if self.header.shape[2] != len(self.th):
            raise ValueError('Receiver template length mismatch')
        self.dst = geometry(meta, self.weights, self.src.device)


@torch.inference_mode()
def export(args):
    runner = Transfer(args.direction)
    runner.adapter(args.adapter)
    rotary = runner.dst.decoder.rotary_emb
    rope_type = getattr(rotary, 'rope_type', 'default')
    if 'dynamic' in rope_type:
        raise ValueError('Dynamic rotary scaling requires an export implementation with matching updates')
    weights, epsilons = [], []
    for layer in runner.dst.layers:
        norm = getattr(layer.self_attn, 'k_norm', None)
        weights.append(torch.ones(runner.header.shape[-1], device=runner.dst.device) if norm is None else norm.weight)
        epsilons.append(None if norm is None else norm.variance_epsilon)
    data = dict(attention_scaling=float(rotary.attention_scaling), rope_type=rope_type,
                max_position_embeddings=int(runner.dst.config.max_position_embeddings), norm_epsilon=epsilons)
    metadata = dict(runner.meta, format='kv-crosswalk-adapter-v2', receiver_geometry=json.dumps(data),
                    training_checkpoint_sha256=sha256(args.adapter.read_bytes()).hexdigest())
    tensors = dict(runner.weights, target_norm=torch.stack(weights), target_inv_freq=rotary.inv_freq)
    if runner.meta.get('token_identity') == 'receiver_first_layer':
        vocabulary = runner.dst.decoder.embed_tokens.num_embeddings
        chunks = []
        for start in range(0, vocabulary, 4096):
            ids = torch.arange(start, min(start + 4096, vocabulary), device=runner.dst.device)
            chunks.append(local_features(runner.dst, ids).cpu())
        tensors['token_lookup'] = torch.cat(chunks, dim=1)
        metadata['token_lookup_layout'] = 'key/value,vocabulary,features; before key normalization and RoPE'
        metadata['token_lookup_dtype'] = str(tensors['token_lookup'].dtype)
        metadata['token_lookup_batch'] = '4096'
        ids = torch.linspace(0, vocabulary - 1, 127, device=runner.dst.device).long()
        direct = local_features(runner.dst, ids).float().cpu()
        looked_up = tensors['token_lookup'][:, ids.cpu()].float()
        relative = float((looked_up - direct).norm() / direct.norm())
        if relative > .01:
            raise ValueError(f'Token lookup disagrees with native local projection: {relative}')
        metadata['token_lookup_relative_error'] = str(relative)
    # Check exported position math over the longest tested context, before saving.
    target = geometry(metadata, tensors, runner.dst.device)
    for length in (128, 4096, 22032):
        positions = torch.arange(length, device=runner.dst.device)[None]
        x = torch.empty(1, dtype=runner.dst.dtype, device=runner.dst.device)
        expected = rotary(x, positions)
        actual = target.decoder.rotary_emb(x, positions)
        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
    save_packet(args.out, tensors, metadata)
    print(json.dumps(dict(adapter=str(args.out), receiver_geometry_verified=True)), flush=True)


@torch.inference_mode()
def pack(args):
    torch.set_float32_matmul_precision(args.matmul_precision)
    sender = Sender(args.adapter)
    sender.source_chunk = args.source_chunk
    text = args.document.read_text(encoding='utf-8')
    prefix = sender.mapped(text)
    metadata = dict(format='kv-crosswalk-cache-v1', target=sender.target_name,
                    target_revision=sender.meta['target_revision'],
                    adapter_sha256=sha256(args.adapter.read_bytes()).hexdigest(),
                    document_sha256=sha256(text.encode()).hexdigest())
    save_packet(args.out, {'kv': prefix}, metadata)
    print(json.dumps(dict(cache=str(args.out), source_model=sender.source_name,
                          receiver_weights_loaded=False, prefix_tokens=prefix.shape[2],
                          payload_bytes=prefix.numel() * prefix.element_size(),
                          receiver_token_lookup_bytes=sender.weights['token_lookup'].numel() * sender.weights['token_lookup'].element_size() if 'token_lookup' in sender.weights else 0,
                          source_chunk=args.source_chunk, matmul_precision=args.matmul_precision,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated())), flush=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('export')
    command.add_argument('--direction', choices=('forward', 'reverse'), required=True)
    command.add_argument('--adapter', type=Path, required=True)
    command.add_argument('--out', type=Path, required=True)
    command = commands.add_parser('pack')
    command.add_argument('--adapter', type=Path, required=True)
    command.add_argument('--document', type=Path, required=True)
    command.add_argument('--out', type=Path, required=True)
    command.add_argument('--source-chunk', type=int, default=1024)
    command.add_argument('--matmul-precision', choices=('highest', 'high'), default='highest')
    args = parser.parse_args()
    gpu_idle_for_us()
    globals()[args.command](args)


if __name__ == '__main__':
    main()
