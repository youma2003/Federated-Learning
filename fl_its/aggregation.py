"""Server-side aggregation rules.

fedavg        : weighted mean of the updates (McMahan et al. 2017, ref [5] of the survey)
median        : coordinate-wise median - robust to a minority of malicious vehicles
trimmed_mean  : drop the k largest / smallest values per coordinate, then average
krum          : pick the update closest to its n-f-2 nearest neighbours (Blanchard et al. 2017)
fltrust       : server trains on a small root set; clients weighted by ReLU(cosine) to that reference
                and rescaled to its norm (Cao et al. 2021)
reputation    : see reputation.py (the proposed method)
"""
import torch


def fedavg(deltas: list[torch.Tensor], n_samples: list[int]) -> torch.Tensor:
    w = torch.tensor(n_samples, dtype=torch.float32)
    w = w / w.sum()
    return sum(wi * d for wi, d in zip(w, deltas))


def median(deltas, n_samples=None):
    return torch.stack(deltas).median(dim=0).values


def trimmed_mean(deltas, n_samples=None, trim_ratio=0.2):
    s = torch.stack(deltas).sort(dim=0).values
    k = int(len(deltas) * trim_ratio)
    if k == 0 or len(deltas) - 2 * k <= 0:
        return s.mean(dim=0)
    return s[k:len(deltas) - k].mean(dim=0)


def krum(deltas, n_samples=None, f=1):
    n = len(deltas)
    f = max(0, min(f, (n - 3) // 2))
    X = torch.stack(deltas)
    d = torch.cdist(X, X) ** 2
    m = n - f - 2
    scores = [d[i][torch.arange(n) != i].sort().values[:m].sum().item() for i in range(n)]
    return deltas[int(torch.tensor(scores).argmin())]


def fltrust(deltas, server_delta):
    g0 = server_delta
    g0n = g0.norm() + 1e-12
    ts = [torch.relu(torch.dot(d, g0) / (d.norm() * g0n + 1e-12)) for d in deltas]
    tot = sum(ts)
    if tot <= 0:
        return torch.zeros_like(g0), [0.0] * len(deltas)
    agg = sum(t * d * (g0n / (d.norm() + 1e-12)) for t, d in zip(ts, deltas)) / tot
    return agg, [float(t / tot) for t in ts]


RULES = {"fedavg": fedavg, "median": median, "trimmed_mean": trimmed_mean}
