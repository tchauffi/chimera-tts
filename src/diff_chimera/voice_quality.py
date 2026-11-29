"""Voice-quality measures and a waveform discriminator for training the glottal source toward real speech.

harmonic_measures   per-frame H1-H2 and H1-H4 (dB): the level of the first harmonic over the second and the fourth, the
                    classic breathiness / voice-quality measures (breathy: large H1-H2; pressed: small or negative).
                    Measured at a given f0 (the speech's measured pitch) on a long-window STFT; differentiable in the
                    audio, so a resynthesis can be trained to match the real recording's values frame by frame.
MPD                 multi-period waveform discriminator (HiFi-GAN): the signal folded at periods 2, 3, 5, 7, 11 samples and
                    2-D convolutions over it, which hears pulse shape and periodicity that a mel spectrogram averages out.
                    Returns logits and feature maps (for feature matching between a resynthesis and its real recording).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def harmonic_measures(y: torch.Tensor, f0: torch.Tensor, n_frames: int, sr: int = 24000, n_fft: int = 2048, hop: int = 240):
    """y [B, S] audio, f0 [B, F] Hz on the state rows (row k at (k+1)*10 ms) -> dict H1H2, H1H4 [B, F] in dB.
    Each harmonic's amplitude is the largest STFT magnitude within +-2 bins of h*f0 (11.7 Hz bins at 24 kHz)."""
    w = torch.hann_window(n_fft, device=y.device, dtype=y.dtype)
    S = torch.stft(y, n_fft, hop, window=w, center=True, return_complex=True).abs()[..., 1:n_frames + 1]   # [B, bins, F]
    if S.shape[-1] < n_frames:
        S = F.pad(S, (0, n_frames - S.shape[-1]), mode="replicate")
    bins = S.shape[1]
    df = sr / n_fft
    off = torch.arange(-2, 3, device=y.device)

    def amp(h):
        c = torch.round(h * f0 / df).long()                                  # [B, F]
        idx = (c[..., None] + off).clamp(1, bins - 1)                       # [B, F, 5]
        g = torch.gather(S.transpose(1, 2), 2, idx)                          # [B, F, 5]
        return g.amax(-1)

    a1, a2, a4 = amp(1), amp(2), amp(4)
    db = lambda a, b: 20 * torch.log10((a + 1e-7) / (b + 1e-7))
    return dict(H1H2=db(a1, a2), H1H4=db(a1, a4))


class _PeriodD(nn.Module):
    def __init__(self, period: int, ch=(32, 64, 128, 256)):
        super().__init__()
        self.p = period
        wn = nn.utils.parametrizations.weight_norm
        layers, c_in = [], 1
        for c in ch:
            layers.append(wn(nn.Conv2d(c_in, c, (5, 1), (3, 1), padding=(2, 0)))); c_in = c
        layers.append(wn(nn.Conv2d(c_in, c_in, (5, 1), 1, padding=(2, 0))))
        self.convs = nn.ModuleList(layers)
        self.post = wn(nn.Conv2d(c_in, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        B, T = x.shape
        if T % self.p:
            x = F.pad(x, (0, self.p - T % self.p), mode="reflect")
        h = x.view(B, 1, -1, self.p)
        feats = []
        for c in self.convs:
            h = F.leaky_relu(c(h), 0.1); feats.append(h)
        return self.post(h).flatten(1), feats


class MPD(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.ds = nn.ModuleList([_PeriodD(p) for p in periods])

    def forward(self, x):
        """x [B, S] (level-normalised) -> list of (logits, feature maps) per period."""
        return [d(x) for d in self.ds]


def d_loss(D, real, fake):
    """Hinge loss for the discriminator."""
    loss = 0.0
    for (lr, _), (lf, _) in zip(D(real), D(fake.detach())):
        loss = loss + torch.relu(1 - lr).mean() + torch.relu(1 + lf).mean()
    return loss


def g_losses(D, real, fake):
    """(adversarial hinge for the generator, feature matching L1 against the paired real audio)."""
    adv, fm = 0.0, 0.0
    outs_r, outs_f = D(real), D(fake)
    for (lr, fr), (lf, ff) in zip(outs_r, outs_f):
        adv = adv - lf.mean()
        for a, b in zip(fr, ff):
            fm = fm + (a.detach() - b).abs().mean()
    return adv, fm
