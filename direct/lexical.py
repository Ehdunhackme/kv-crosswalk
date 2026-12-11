"""Make a source first-layer value vector available at each receiver row."""

from bisect import bisect_left, bisect_right
import torch


def lexical_rows(x, source, target, mode):
    ends = [b for _, b in source]
    if mode == "causal":
        positions = [bisect_right(ends, b) - 1 for _, b in target]
    elif mode == "cover":
        positions = [bisect_left(ends, b) for _, b in target]
    else:
        raise ValueError(f"Unknown lexical alignment {mode}")
    idx = torch.tensor(positions, device=x.device)
    # ModelPair orders streams by receiver layer, key then value; layer zero maps to source zero.
    return x[1, idx.clamp_min(0)] * (idx >= 0)[:, None]


def append_lexical(features, x, ss, ts, mode, scale):
    raw = lexical_rows(x, ss, ts, mode)
    return torch.cat([features, raw.unsqueeze(0) * scale], dim=-1)
