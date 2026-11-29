"""Small neural residual on the linear model's harmonic envelope.

The physical model predicts the radiated level of each harmonic (dB). The FDTD voice (and real
speech) differ from it by a few dB. `Correction` adds a bounded, learned dB term per harmonic,
conditioned on the articulators, f0, the harmonic's frequency and the local shape of the
physical prediction. Gain/tilt of the source are still profiled out in closed form, so the net
only has to model what an affine-in-log2(h) source cannot.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def masked_mean(x, mask):
    return (x * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)


def features(u, f0, fq, base_db, mask):
    """u [B,n_art] in [0,1]; f0 [B]; fq, base_db, mask [B,H]. Returns [B,H,n_art+6]."""
    H = fq.shape[1]
    base = torch.where(mask > 0, base_db, masked_mean(base_db, mask).expand_as(base_db))
    bc = (base - masked_mean(base, mask)) / 20.0
    prev = torch.cat([bc[:, :1], bc[:, :-1]], 1)
    nxt = torch.cat([bc[:, 1:], bc[:, -1:]], 1)
    uu = ((u - 0.5) * 2)[:, None, :].expand(-1, H, -1)
    col = lambda t: t[:, :, None]
    return torch.cat(
        [uu, col((f0 / 100.0 - 1.2)[:, None].expand_as(fq)), col(fq / 1000.0 - 1.5),
         col(torch.log2(fq / f0[:, None]) / 5.0), col(bc), col(prev), col(nxt)], -1)


class Correction(nn.Module):
    def __init__(self, hidden: int = 64, bound_db: float = 8.0, n_art: int = 8):
        super().__init__()
        self.bound = bound_db
        self.net = nn.Sequential(nn.Linear(n_art + 6, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, u, f0, fq, base_db, mask):
        """dB correction [B,H] (zero at initialisation)."""
        x = features(u, f0, fq, base_db, mask)
        return self.bound * torch.tanh(self.net(x)[..., 0] / self.bound)


def profiled_residual(target, pred, fq, f0, mask):
    """Residual of target-pred after removing the best per-sample a + b*log2(fq/f0). [B,H]."""
    r = target - pred
    x = torch.log2(fq / f0[:, None])
    n = mask.sum(1)
    sx, sxx = (mask * x).sum(1), (mask * x * x).sum(1)
    sy, sxy = (mask * r).sum(1), (mask * x * r).sum(1)
    det = (n * sxx - sx * sx).clamp_min(1e-9)
    b = (n * sxy - sx * sy) / det
    a = (sy - b * sx) / n.clamp_min(1)
    return (r - a[:, None] - b[:, None] * x) * mask


def rmse(res, mask):
    return torch.sqrt((res**2).sum() / mask.sum())


def load_correction(path: str = "data/correction.pt") -> Correction:
    ck = torch.load(path, weights_only=True)
    net = Correction(hidden=ck["hidden"], n_art=ck.get("n_art", 7)).double()
    net.load_state_dict(ck["state"])
    return net.eval()
