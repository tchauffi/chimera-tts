"""Fitting articulators to harmonic levels: shared by the scripts and the UI server."""

from __future__ import annotations

import math

import numpy as np
import torch

from .harmonics import lstsq_gain_tilt, predict_db
from .tract import NEUTRAL

FREE = ["jaw", "tb_x", "tb_y", "lip_ap", "lip_prot", "root", "larynx", "velum"]
LO = dict(jaw=0.0, tb_x=1.8, tb_y=5.8, lip_ap=0.2, lip_prot=0.0, root=-0.8, larynx=-0.5, velum=-0.15)
HI = dict(jaw=2.0, tb_x=4.2, tb_y=8.0, lip_ap=1.8, lip_prot=1.2, root=0.8, larynx=0.5, velum=1.0)
U_NEUTRAL = torch.tensor([min(max((NEUTRAL[k] - LO[k]) / (HI[k] - LO[k]), 0.02), 0.98) for k in FREE], dtype=torch.float64)
SR = 16000
WIN = 1280  # 80 ms analysis window for recordings


def eq_basis(fq, f0, k: int):
    """Design matrix [H, 2+k] for the source (gain, tilt in log2 h) and k smooth channel-EQ shapes.

    The EQ shapes are cosines in log-frequency over 100-3600 Hz: a low-order model of microphone,
    room and codec coloration that a recording has and the synthetic voice does not.
    """
    x = torch.log2(fq / f0)
    cols = [torch.ones_like(x), x]
    if k > 0:
        t = (torch.log(fq) - math.log(100.0)) / (math.log(3600.0) - math.log(100.0))
        cols += [torch.cos(math.pi * j * t) for j in range(1, k + 1)]
    return torch.stack(cols, 1)


def profiled_eq(base, db, fq, f0, k: int, lam: float):
    """Closed-form ridge fit of source gain/tilt (free) and k EQ shapes (penalty `lam`, in sum-of-squares units).

    Returns (residual [H], penalty scalar). Differentiable in `base`.
    """
    A = eq_basis(fq, f0, k)
    y = db - base
    reg = torch.diag(torch.tensor([0.0, 0.0] + [lam] * k, dtype=A.dtype))
    x = torch.linalg.solve(A.T @ A + reg, A.T @ y)
    return y - A @ x, lam * (x[2:] ** 2).sum()


def sample_u(rng, n):
    """Random postures in [0,1]^len(FREE). Speech keeps the velum closed most of the time: 60% closed (u=0)."""
    u = rng.uniform(0.0, 1.0, (n, len(FREE)))
    vi = FREE.index("velum")
    u[:, vi] = np.where(rng.random(n) < 0.6, 0.0, u[:, vi])
    return u


def to_artic(u):
    return {**NEUTRAL, **{k: LO[k] + (HI[k] - LO[k]) * u[i] for i, k in enumerate(FREE)}}


def peaks(freqs, mag, min_f=150.0):
    db = 20 * torch.log10(mag)
    return [freqs[i].item() for i in range(1, len(db) - 1) if freqs[i] >= min_f and db[i] > db[i - 1] and db[i] >= db[i + 1]]


def objective(m, u, fq, db, f0, lam_p, lam_s, hard=False, corr=None, eq_k=0, eq_lam=2.0):
    """(data MSE in dB^2, total objective). Gain and tilt are profiled out in closed form.

    `corr`: optional trained `Correction` adding a learned dB term to the physical prediction.
    """
    mag, tubes = m([to_artic(u)], hard=hard, freqs=fq, return_areas=True)
    base = predict_db(mag[0], fq, torch.tensor(0.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64), f0)
    if corr is not None:
        f0t = torch.as_tensor(float(f0), dtype=torch.float64)[None]
        ones = torch.ones(1, fq.shape[0], dtype=torch.float64)
        base = base + corr(u[None], f0t, fq[None], base[None], ones)[0]
    if eq_k > 0:
        res, pen = profiled_eq(base, db, fq, f0, eq_k, eq_lam)
        data = res.pow(2).mean() + pen / res.shape[0]
    else:
        g, t = lstsq_gain_tilt(base, db, fq, f0)
        res = db - (base + g + t * torch.log2(fq / f0))
        data = res.pow(2).mean()
    prior = ((u - U_NEUTRAL) ** 2).mean()
    r = torch.sqrt(tubes[0] + 1e-3)
    smooth = (r[2:] - 2 * r[1:-1] + r[:-2]).pow(2).mean()
    return data, data + lam_p * prior + lam_s * smooth


def fit_one(m, fq, db, f0, steps, restarts, lam_p, lam_s, gen, corr=None, eq_k=0, eq_lam=2.0, inits=None, lr=0.05):
    """Adam from neutral (+ random restarts), or from the given `inits` (list of u in [0,1]^7).

    Returns (total, data_mse, u) of the best start by final objective.
    """
    starts = []
    if inits is not None:
        starts = [torch.log(i.clamp(0.02, 0.98) / (1 - i.clamp(0.02, 0.98))) for i in inits]
    else:
        for r in range(restarts):
            starts.append(torch.log(U_NEUTRAL / (1 - U_NEUTRAL)) if r == 0 else torch.randn(len(FREE), generator=gen, dtype=torch.float64) * 1.2)
    best = None
    for z0 in starts:
        z = z0.clone().requires_grad_()
        opt = torch.optim.Adam([z], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            _, tot = objective(m, torch.sigmoid(z), fq, db, f0, lam_p, lam_s, corr=corr, eq_k=eq_k, eq_lam=eq_lam)
            tot.backward()
            opt.step()
        with torch.no_grad():
            data, tot = objective(m, torch.sigmoid(z), fq, db, f0, lam_p, lam_s, hard=True, corr=corr, eq_k=eq_k, eq_lam=eq_lam)
        if best is None or tot.item() < best[0]:
            best = (tot.item(), data.item(), torch.sigmoid(z).detach())
    return best


# ---- recordings
def harmonic_levels(seg, f0, f_max=3500.0):
    w = np.hanning(len(seg))
    S = np.abs(np.fft.rfft(seg * w))
    res = SR / len(seg)
    hs = np.arange(1, int(f_max // f0) + 1)
    lv = np.array([S[max(int(round(h * f0 / res)) - 3, 0): int(round(h * f0 / res)) + 4].max() for h in hs])
    return hs * f0, 20 * np.log10(lv + 1e-9)


def refine_f0(seg, f0, f_max=3500.0):
    best, bs = f0, -1e9
    for c in np.linspace(f0 * 0.96, f0 * 1.04, 41):
        sc = harmonic_levels(seg, c, f_max)[1].mean()
        if sc > bs:
            best, bs = c, sc
    return best


def estimate_f0(seg):
    """Coarse f0 of a short voiced segment (autocorrelation, 70-300 Hz)."""
    x = seg - seg.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    lo, hi = int(SR / 300), int(SR / 70)
    return SR / (lo + int(np.argmax(ac[lo:hi])))
