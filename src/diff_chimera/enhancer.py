"""Enhancer: the physics output's mel spectrogram -> the mel of how that utterance sounds when a person says it.

An optional output mode. The physics decides what is said and how (words, timing, pitch, body, articulation); the enhancer,
trained on pairs (resynthesis of a real recording through the physics, the real recording), restores the spectral detail
the lumped model lacks; a pretrained neural vocoder (Vocos, 24 kHz, LibriTTS) turns the enhanced mel into a waveform.

  mel space    Vocos's: 24 kHz, n_fft 1024, hop 256, 100 mel bands, log magnitude; audio level-normalised to RMS 0.05
  Enhancer     residual: mel_out = mel_in + f(mel_in | z, domain), f initialised to zero (starts as the identity).
               Dilated residual conv blocks (FiLM-conditioned on the voice latent z and the recording domain) + 2
               transformer layers for context. Domain 0: MLS (16 kHz, room noise), 1: LibriTTS-R (restored, clean)
  MelCritic    2-D convolutional discriminator on mel patches (spectral norm), with feature maps for feature matching
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_RMS = 0.05


def level(y: torch.Tensor) -> torch.Tensor:
    return y / (y.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8) * TARGET_RMS


class _Block(nn.Module):
    def __init__(self, d, dil, c):
        super().__init__()
        self.conv = nn.Conv1d(d, d, 3, padding=dil, dilation=dil)
        self.pw = nn.Conv1d(d, d, 1)
        self.film = nn.Linear(c, 2 * d)
        self.norm = nn.GroupNorm(8, d)

    def forward(self, h, c):
        g, b = self.film(c).chunk(2, -1)
        u = self.norm(F.gelu(self.conv(h)))
        u = u * (1 + g[..., None]) + b[..., None]
        return h + self.pw(F.gelu(u))


class Enhancer(nn.Module):
    def __init__(self, n_mels: int = 100, d: int = 384, z_dim: int = 16, n_domains: int = 2):
        super().__init__()
        self.dom = nn.Embedding(n_domains, 16)
        c = z_dim + 16
        self.inp = nn.Conv1d(n_mels, d, 5, padding=2)
        self.blocks = nn.ModuleList([_Block(d, dl, c) for dl in (1, 2, 4, 8, 16, 1, 2, 4, 8, 16)])
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        self.out = nn.Conv1d(d, n_mels, 5, padding=2)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, mel, z, domain):
        """mel [B, n_mels, T] (log), z [B, z_dim], domain [B] long -> enhanced log mel [B, n_mels, T]."""
        c = torch.cat([z, self.dom(domain)], -1)
        h = self.inp(mel)
        for b in self.blocks:
            h = b(h, c)
        h = h + self.tr(h.transpose(1, 2)).transpose(1, 2)
        return mel + self.out(h)


class MelCritic(nn.Module):
    def __init__(self):
        super().__init__()
        sn = nn.utils.spectral_norm
        ch = [1, 32, 64, 128, 256]
        self.convs = nn.ModuleList([sn(nn.Conv2d(ch[i], ch[i + 1], (3, 9), (2 if i else 1, 2 if i else 1), (1, 4))) for i in range(4)])
        self.post = sn(nn.Conv2d(256, 1, 3, 1, 1))

    def forward(self, mel):
        h, feats = mel[:, None], []
        for c in self.convs:
            h = F.leaky_relu(c(h), 0.2); feats.append(h)
        return self.post(h).flatten(1), feats


def load_enhancer(path: str = "data/enhancer.pt", device: str = "cuda") -> Enhancer:
    ck = torch.load(path, weights_only=False, map_location=device)
    m = Enhancer(**ck.get("config", {})).to(device)
    m.load_state_dict(ck["state"]); m.eval()
    return m
