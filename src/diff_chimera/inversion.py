"""Amortized inversion: a net that proposes articulators from a harmonic spectrum.

The encoder sees the harmonic levels with source gain/tilt removed (so it is invariant to them),
the harmonic frequencies and f0. It has several heads trained with a relaxed winner-takes-all
loss, so for an ambiguous spectrum the heads spread over different plausible postures instead of
averaging into one blurry guess. Gradient descent through the physical model refines each.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .correction import profiled_residual
from .fitting import FREE

HMAX = 40
N_ART = len(FREE)


def encoder_input(db, f0, fq, mask):
    """db, fq, mask [B,H]; f0 [B] -> [B, 3*H+1]. Detrended levels (affine in log2 h removed)."""
    det = profiled_residual(db, torch.zeros_like(db), fq, f0, mask)
    return torch.cat([det / 10.0, mask, fq * mask / 3500.0, (f0 / 100.0 - 1.2)[:, None]], 1)


def pad_harmonics(fq_list, db_list, f0_list, hmax: int = HMAX):
    """Ragged lists of numpy/torch vectors -> padded tensors (fq, db, mask [B,hmax], f0 [B])."""
    B = len(f0_list)
    fq = torch.full((B, hmax), 100.0, dtype=torch.float64)
    db = torch.zeros(B, hmax, dtype=torch.float64)
    mask = torch.zeros(B, hmax, dtype=torch.float64)
    for i, (f, d) in enumerate(zip(fq_list, db_list)):
        n = min(len(f), hmax)
        fq[i, :n] = torch.as_tensor(f[:n], dtype=torch.float64)
        db[i, :n] = torch.as_tensor(d[:n], dtype=torch.float64)
        mask[i, :n] = 1.0
    return fq, db, mask, torch.as_tensor(f0_list, dtype=torch.float64)


class Encoder(nn.Module):
    def __init__(self, heads: int = 4, hidden: int = 384, hmax: int = HMAX):
        super().__init__()
        self.heads = heads
        self.body = nn.Sequential(
            nn.Linear(3 * hmax + 1, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.out = nn.Linear(hidden, heads * N_ART)

    def forward(self, x):
        """[B, heads, N_ART] articulator proposals in [0,1] (fractions of each articulator's range)."""
        return torch.sigmoid(self.out(self.body(x))).view(-1, self.heads, N_ART)


def wta_loss(pred, target, eps: float = 0.05):
    """Relaxed winner-takes-all: best head gets the gradient, the others a small share."""
    e = ((pred - target[:, None, :]) ** 2).mean(-1)  # [B, heads]
    return ((1 - eps) * e.min(1).values + eps * e.mean(1)).mean()


def load_encoder(path: str = "data/encoder.pt") -> Encoder:
    ck = torch.load(path, weights_only=True)
    net = Encoder(heads=ck["heads"], hidden=ck["hidden"]).double()
    net.load_state_dict(ck["state"])
    return net.eval()


def random_eq(B: int, k: int, sigma_db: float, fq, gen=None):
    """Random smooth channel colorations [B,H]: k cosine shapes in log-frequency, coefficients ~ N(0, sigma)."""
    t = (torch.log(fq) - math.log(100.0)) / (math.log(3600.0) - math.log(100.0))
    w = torch.randn(B, k, dtype=torch.float64, generator=gen) * sigma_db
    shapes = torch.stack([torch.cos(math.pi * j * t) for j in range(1, k + 1)], 1)  # [B,k,H]
    return (w[:, :, None] * shapes).sum(1)
