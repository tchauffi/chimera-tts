"""Speech-to-speech through the physics: an encoder from audio to the CHIMERA voice's realized state at 100 Hz.

audio --(log-mel + WavLM features)--> S2SEncoder --> state: 17 realized articulators, f0, abduction, breath gate
      --> GeomNet + Renderer (renderer.py) --> audio

The state is what the FDTD voice realizes, not what the score commands: the articulators after their dynamics and the
glottis state after the source dynamics (lung pressure is constant at 7.2 cmH2O and closure 0 in the engine's speech,
so neither is predicted). Frame row k sits at (k + 1) * 10 ms (renderer.py convention): it covers audio samples
[k * 240, (k + 1) * 240) at 24 kHz.
Step 1 trains the encoder on the paired FDTD dataset (scripts/train_s2s.py); step 2 fine-tunes it on real speech by
analysis-by-synthesis.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torchaudio

from .geomnet import A_MAX, A_MIN
from .renderer import CM_H2O

PRESSURE = 7.2          # cmH2O, the engine's speech lung pressure
SSL_NAME = "microsoft/wavlm-base-plus"
SSL_LAYER = 6
N_STATE = 17 + 3        # articulators, log f0, abduction, gate


# ------------------------------------------------------------------ features
class MelFeatures(nn.Module):
    """Level-invariant log-mel at 100 Hz aligned with the state rows: RMS-normalised waveform, floor 60 dB below the
    utterance's peak band energy, mean log level removed."""

    def __init__(self, sr: int = 24000, n_mels: int = 80):
        super().__init__()
        self.m = torchaudio.transforms.MelSpectrogram(sr, n_fft=1024, hop_length=240, n_mels=n_mels, f_min=40, f_max=sr / 2, power=1.0)

    def forward(self, y: torch.Tensor, n_frames: int) -> torch.Tensor:
        """y [B, S] at 24 kHz -> [B, n_frames, n_mels]."""
        y = y / (y.pow(2).mean(1, keepdim=True).sqrt() + 1e-8)
        M = self.m(y)[..., 1:n_frames + 1]                    # STFT frame j is centred at j*10 ms; row k at (k+1)*10 ms
        if M.shape[-1] < n_frames:
            M = nn.functional.pad(M, (0, n_frames - M.shape[-1]), mode="replicate")
        L = torch.log(M + M.amax(dim=(1, 2), keepdim=True) * 1e-3)
        return (L - L.mean(dim=(1, 2), keepdim=True)).transpose(1, 2)


class SSLFeatures:
    """WavLM hidden states (layer SSL_LAYER) at 50 Hz from 16 kHz audio; .to_frames interpolates them onto the state rows."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(SSL_NAME).to(device).eval().half()
        self.device = device

    @torch.inference_mode()
    def __call__(self, y16: np.ndarray) -> np.ndarray:
        x = torch.tensor((y16 - y16.mean()) / (y16.std() + 1e-7), dtype=torch.float16, device=self.device)[None]
        return self.m(x, output_hidden_states=True).hidden_states[SSL_LAYER][0].float().cpu().numpy().astype(np.float16)


def ssl_to_frames(h: torch.Tensor, n_frames: int) -> torch.Tensor:
    """h [B, T50, D] (WavLM frame i centred at ~ i*20 + 12.5 ms) -> [B, n_frames, D] at the state rows ((k+1)*10 ms)."""
    pos = ((torch.arange(n_frames, device=h.device, dtype=torch.float32) + 1) * 10.0 - 12.5) / 20.0
    pos = pos.clamp(0, h.shape[1] - 1)
    i0 = pos.floor().long(); i1 = (i0 + 1).clamp(max=h.shape[1] - 1); f = (pos - i0)[None, :, None]
    return h[:, i0] * (1 - f) + h[:, i1] * f


# ------------------------------------------------------------------ encoder
class S2SEncoder(nn.Module):
    def __init__(self, n_mels: int = 80, n_ssl: int = 768, d: int = 256, layers: int = 4, heads: int = 4, use_ssl: bool = True):
        super().__init__()
        self.use_ssl = use_ssl
        self.mel_in = nn.Sequential(nn.Conv1d(n_mels, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, 5, padding=2))
        if use_ssl:
            self.ssl_in = nn.Sequential(nn.LayerNorm(n_ssl), nn.Linear(n_ssl, d))
        self.pos = nn.Conv1d(d, d, 31, padding=15, groups=16)   # convolutional relative position (as in wav2vec 2.0)
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True), layers,
                                        enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_STATE))
        self.register_buffer("lo", torch.tensor(A_MIN)); self.register_buffer("hi", torch.tensor(A_MAX))

    def forward(self, mel: torch.Tensor, ssl: torch.Tensor | None = None, mask: torch.Tensor | None = None) -> dict:
        """mel [B, F, n_mels], ssl [B, F, D] (already on the state rows), mask [B, F] True = valid -> state dict."""
        h = self.mel_in(mel.transpose(1, 2)).transpose(1, 2)
        if self.use_ssl:
            h = h + self.ssl_in(ssl)
        h = h + nn.functional.gelu(self.pos(h.transpose(1, 2))).transpose(1, 2)
        h = self.tr(h, src_key_padding_mask=None if mask is None else ~mask)
        z = self.out(h)
        x = self.lo + (self.hi - self.lo) * torch.sigmoid(z[..., :17])
        f0 = 110.0 * torch.exp(1.2 * torch.tanh(z[..., 17] / 1.2))       # ~33 .. 365 Hz
        return dict(x=x, f0=f0, abduction=0.4 * torch.sigmoid(z[..., 18]), gate=torch.sigmoid(z[..., 19]), gate_logit=z[..., 19])


def state_to_src(st: dict) -> dict:
    """Encoder state -> the renderer's source dict (as SourceDynamics would give it)."""
    gate = st["gate"]
    pr = PRESSURE * torch.exp(st["press"]) if "press" in st else PRESSURE      # per-frame lung pressure (cmH2O), if given
    effort = ((pr * gate).abs() - 2.2).div(10.0).clamp(0, 1)
    return dict(f0=st["f0"], abduction=st["abduction"], closure=torch.zeros_like(gate), effort=effort, gate=gate,
                p_lung=pr * gate * CM_H2O)


def resynthesize(renderer, st: dict) -> torch.Tensor:
    """Encoder state -> audio [B, F*240] at 24 kHz through GeomNet and the calibrated renderer."""
    return renderer.render(renderer.geometry(st["x"]), state_to_src(st))


def load_s2s(path: str = "data/s2s_encoder.pt", device: str = "cuda") -> S2SEncoder:
    ck = torch.load(path, weights_only=False, map_location=device)
    m = S2SEncoder(**ck.get("config", {})).to(device)
    m.load_state_dict(ck["state"]); m.eval()
    return m
