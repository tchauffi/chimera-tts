"""Harmonic analysis of a steady voiced signal and the source-filter prediction of it."""

from __future__ import annotations

import math

import numpy as np
import torch

FS = 48000.0


def harmonic_db(x: np.ndarray, f0: float, fs: float = FS, f_max: float = 4500.0, seconds: float = 0.5):
    """Amplitude (dB) of each harmonic of f0 in the last `seconds` of x. Returns (freqs, db)."""
    seg = np.asarray(x[-int(seconds * fs):], dtype=np.float64)
    w = np.hanning(len(seg))
    S = np.abs(np.fft.rfft(seg * w)) / w.sum() * 2
    f = np.fft.rfftfreq(len(seg), 1 / fs)
    hs = np.arange(1, int(f_max // f0) + 1)
    db = np.empty(len(hs))
    for n, h in enumerate(hs):
        i = int(np.argmin(np.abs(f - h * f0)))
        db[n] = 20 * np.log10(S[i - 3: i + 4].max() + 1e-12)
    return hs * f0, db


def predict_db(mag: torch.Tensor, freqs: torch.Tensor, gain: torch.Tensor, tilt: torch.Tensor, f0: float):
    """Radiated-pressure harmonic levels: gain + tilt*log2(h) + 20log10(|H| * 2*pi*f)  (dB)."""
    h = freqs / f0
    return gain + tilt * torch.log2(h) + 20 * torch.log10(mag * 2 * math.pi * freqs)


def lstsq_gain_tilt(model_db: torch.Tensor, target_db: torch.Tensor, freqs: torch.Tensor, f0: float):
    """Best (gain, tilt) in closed form for fixed model_db (no source terms in model_db)."""
    x = torch.log2(freqs / f0)
    A = torch.stack([torch.ones_like(x), x], 1)
    sol = torch.linalg.lstsq(A, (target_db - model_db)[:, None]).solution[:, 0]
    return sol[0], sol[1]
