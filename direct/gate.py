"""Learn source-only attention weights over a window of completed source tokens."""

from bisect import bisect_right
import random
import torch
from torch.nn import functional as F

N_FEATURES = 6


def candidates(source, target, x):
    ends = [b for _, b in source]
    indices = []
    geometry = []
    for a, b in target:
        last = bisect_right(ends, b) - 1
        row = []
        features = []
        for age in range(3):
            j = last - age
            row.append(j)
            s, e = source[max(0, j)]
            overlap = max(0, min(b, e) - max(a, s)) / (b - a)
            features.append((overlap, -age, -min(16, max(0, b - e)) / 4, min(16, e - s) / 4))
        indices.append(row)
        geometry.append(features)
    idx = torch.tensor(indices, device=x.device)
    neighborhoods = x[:, idx.clamp_min(0)]
    geom = x.new_tensor(geometry).unsqueeze(0).expand(x.shape[0], -1, -1, -1)
    similarity = F.cosine_similarity(neighborhoods, neighborhoods[:, :, :1], dim=-1, eps=1e-6)
    rms = neighborhoods.square().mean(-1).clamp_min(1e-8).log().clamp(-12, 12) * 0.25
    features = torch.cat([geom, similarity.unsqueeze(-1), rms.unsqueeze(-1)], dim=-1)
    return neighborhoods, features, idx >= 0


def weights(features, valid, theta=None):
    logits = 0.9 * features[..., 0] + 0.85 * features[..., 1]
    if theta is not None:
        logits = logits + (features * theta[:, None, None, :]).sum(-1)
    return logits.masked_fill(~valid, -1e4).softmax(-1) * valid


def soft_rows(x, source, target, theta=None):
    src, features, valid = candidates(source, target, x)
    return (weights(features, valid, theta).unsqueeze(-1) * src).sum(2)


def observations(x, y, ss, ts, fit):
    neighbors, features, valid = candidates(ss, ts, x)
    w, b = fit
    projected = (neighbors.flatten(1, 2) @ w + b).reshape(*neighbors.shape[:3], w.shape[-1])
    residual = projected - y.unsqueeze(2)
    gram = residual @ residual.transpose(-1, -2)
    gram = gram / (
        y.square().mean((1, 2), keepdim=True).unsqueeze(-1).clamp_min(1e-7) * y.shape[-1]
    )
    return tuple(t.detach().cpu() for t in (features, valid, gram))


def fit_gate(bank, device):
    theta = torch.zeros(bank[0][0].shape[0], N_FEATURES, device=device, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.025)
    order = list(range(len(bank)))
    rng = random.Random(1421)
    for _ in range(3):
        rng.shuffle(order)
        for i in order:
            f, valid, gram = (t.to(device) for t in bank[i])
            p = weights(f, valid, theta)
            loss = ((p.unsqueeze(-1) * gram * p.unsqueeze(-2)).sum((-2, -1)) * valid.any(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return theta.detach()
