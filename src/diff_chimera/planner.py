"""Neural planner: planned segments (IPA, kind, stress, nasality, word boundaries, language, planner settings) -> segment
durations and the 22 commanded control tracks (value, weight) at 100 Hz, as the CHIMERA engine's score would blend them.

Stage A distils the rule-based planner (phonetics/planner.rs) from the paired dataset; the commanded tracks then go
through ArticDynamics / SourceDynamics (renderer.py) to realized articulators and glottis state, so the planner can
later be trained end to end through the differentiable renderer.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .geomnet import ENGINE_NAMES

CONTROL_NAMES = ENGINE_NAMES + ["abduction", "closure", "breath", "f0", "vibrato"]  # engine ControlKey order
N_CTRL = len(CONTROL_NAMES)
KINDS = ["vowel", "stop", "fricative", "nasal", "approximant", "lateral", "trill", "tap", "affricate", "click", "pause", "?"]
N_PARAM = 26
# scale of each control's value, to normalise the regression (cm for articulators, cm^2, 0..1, Hz)
VALUE_SCALE = [1.0] * 17 + [0.3, 1.0, 1.0, 100.0, 10.0]
VALUE_MEAN = [0.6, 2.9, 6.85, 6.45, 7.3, 0.0, 0.0, 0.7, 0.2, 0.5, 0.0, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 110.0, 0.0]


class Planner(nn.Module):
    def __init__(self, vocab: list[str], d: int = 256, enc_layers: int = 4, dec_layers: int = 4, heads: int = 4, n_voice: int = 0,
                 n_style: int = 0, n_scale: int = 0, n_extra: int = 0):
        super().__init__()
        self.n_voice, self.n_style, self.n_scale, self.n_extra = n_voice, n_style, n_scale, n_extra
        self.vocab = {s: i + 1 for i, s in enumerate(vocab)}  # 0 = padding / unknown
        self.tok = nn.Embedding(len(vocab) + 1, d)
        self.kind = nn.Embedding(len(KINDS), d)
        self.stress = nn.Embedding(4, d)          # none, 0, 1, 2
        self.flags = nn.Linear(3, d)              # nasal, word-final, language (en=1)
        self.param = nn.Linear(N_PARAM, d)
        if n_voice:  # the speaker's body (voice_ae.voice_norm: 6 parameters in [-1, 1]); zero-initialised
            self.voice = nn.Linear(n_voice, d)
            nn.init.zeros_(self.voice.weight); nn.init.zeros_(self.voice.bias)
        if n_style:  # the voice-style latent z (voice_ae VAE), into the phone encoder and the frame decoder; zero-initialised
            self.style = nn.Linear(n_style, d); self.style_dec = nn.Linear(n_style, d)
            for m in (self.style, self.style_dec):
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.pos = nn.Linear(16, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True), enc_layers)
        self.dur = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.frame_in = nn.Linear(d + 8, d)
        self.dec = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True), dec_layers)
        self.out = nn.Linear(d, 2 * N_CTRL)
        if n_scale:  # log-scale of the realized state per frame (Laplace prior over the voice encoder's states)
            self.scale = nn.Linear(d, n_scale)
            nn.init.zeros_(self.scale.weight); nn.init.constant_(self.scale.bias, -3.0)
        if n_extra:  # per-frame source knobs of the voice autoencoder (vq, asp, press: voice_ae.FrameEncoder); zero-initialised
            self.extra = nn.Linear(d, n_extra)
            nn.init.zeros_(self.extra.weight); nn.init.zeros_(self.extra.bias)
        self.last_log_scale = None
        self.last_extra = None
        self.register_buffer("vscale", torch.tensor(VALUE_SCALE)); self.register_buffer("vmean", torch.tensor(VALUE_MEAN))

    @staticmethod
    def sinus(pos, n=16):
        """Sinusoidal features of a position [..] -> [.., n]."""
        f = torch.exp(torch.arange(n // 2, device=pos.device) * (-math.log(1000.0) / (n // 2)))
        a = pos[..., None] * f
        return torch.cat([torch.sin(a), torch.cos(a)], -1)

    def encode(self, seg: dict):
        """seg: tok, kind, stress [B, S] long; flags [B, S, 3]; params [B, 26]; mask [B, S] bool (True = real)."""
        S = seg["tok"].shape[1]
        idx = torch.arange(S, device=seg["tok"].device, dtype=torch.float32)
        h = self.tok(seg["tok"]) + self.kind(seg["kind"]) + self.stress(seg["stress"]) + self.flags(seg["flags"]) + self.param(seg["params"])[:, None] + self.pos(self.sinus(idx))[None]
        if self.n_voice and seg.get("voice") is not None:
            h = h + self.voice(seg["voice"])[:, None]
        if self.n_style and seg.get("style") is not None:
            h = h + self.style(seg["style"])[:, None]
        h = self.enc(h, src_key_padding_mask=~seg["mask"])
        return h, self.dur(h)[..., 0]  # encodings, log-duration (s)

    def decode(self, h, seg, durs, t_frames, t_start: float = 0.11):
        """Expand segment encodings to frames at times t_frames [B, F] with the segment durations `durs` [B, S] (seconds,
        pauses included), starting at t_start; decode the tracks.
        Returns values [B, F, 22] (physical units) and weights [B, F, 22] (>= 0)."""
        B, S, D = h.shape
        durs = durs * seg["mask"]
        ends = t_start + torch.cumsum(durs, 1)                  # [B, S]
        starts = ends - durs
        t = t_frames
        # soft (differentiable) assignment of frames to segments: narrow sigmoids on the boundaries
        inside = torch.sigmoid((t[:, :, None] - starts[:, None, :]) / 0.004) * torch.sigmoid((ends[:, None, :] - t[:, :, None]) / 0.004)
        inside = inside * seg["mask"][:, None, :]
        w = inside / inside.sum(-1, keepdim=True).clamp_min(1e-6)
        x = w @ h                                                # [B, F, D]
        rel = ((t[:, :, None] - starts[:, None, :]) / durs.clamp_min(1e-3)[:, None, :] * w).sum(-1)  # position within segment
        span = (durs[:, None, :] * w).sum(-1)
        before, after = (t - t_start), (ends[:, -1:] - t)
        feats = torch.stack([rel, span * 10, before, after.clamp(-1, 5), (inside.sum(-1) < 0.5).float(), torch.sin(math.pi * rel), torch.cos(math.pi * rel), (before < 0).float()], -1)
        hin = self.frame_in(torch.cat([x, feats], -1))
        if self.n_style and seg.get("style") is not None:
            hin = hin + self.style_dec(seg["style"])[:, None]
        hd = self.dec(hin)
        y = self.out(hd)
        self.last_log_scale = self.scale(hd) if self.n_scale else None
        self.last_extra = extras_of(self.extra(hd)) if self.n_extra else None
        self.last_assign = w                                     # [B, F, S] frame -> segment weights (for sampling)
        values = self.vmean + self.vscale * y[..., :N_CTRL]
        weights = nn.functional.softplus(y[..., N_CTRL:] - 2.0)
        return values, weights

    def forward(self, seg, t_frames, durs=None):
        h, logd = self.encode(seg)
        d = torch.exp(logd) if durs is None else durs
        v, w = self.decode(h, seg, d, t_frames)
        return v, w, logd


def extras_of(e: torch.Tensor) -> dict:
    """Raw extra outputs [B, F, n] -> the realized per-frame source knobs, bounded as voice_ae.FrameEncoder's:
    vq (-1 breathy .. +1 pressed), asp (log aspiration gain), press (log lung-pressure factor, s2s.state_to_src)."""
    out = dict(vq=torch.tanh(e[..., 0]), asp=2.0 * torch.tanh(e[..., 1] / 2.0))
    if e.shape[-1] >= 3:
        out["press"] = 0.7 * torch.tanh(e[..., 2] / 0.7)
    return out


def load_planner(path: str, device: str = "cuda", n_voice: int | None = None, n_style: int | None = None, n_scale: int | None = None,
                 n_extra: int | None = None) -> "Planner":
    """A planner checkpoint ({state, vocab[, n_voice, n_style, n_scale]}); asking for more than the checkpoint has adds
    zero-initialised inputs / heads (the loaded planner behaves exactly as the checkpoint)."""
    ck = torch.load(path, weights_only=False, map_location=device)
    hv, hs, hc, he = ck.get("n_voice", 0), ck.get("n_style", 0), ck.get("n_scale", 0), ck.get("n_extra", 0)
    wv = hv if n_voice is None else n_voice; ws = hs if n_style is None else n_style; wc = hc if n_scale is None else n_scale
    we = he if n_extra is None else n_extra
    p = Planner(ck["vocab"], n_voice=wv, n_style=ws, n_scale=wc, n_extra=we).to(device)
    missing = p.load_state_dict(ck["state"], strict=(wv, ws, wc, we) == (hv, hs, hc, he))
    if (wv, ws, wc, we) != (hv, hs, hc, he):
        assert all(k.startswith(("voice.", "style.", "style_dec.", "scale.", "extra.")) for k in missing.missing_keys), missing
    return p


# order of the realized state the scale head covers: 17 articulators, abduction, breath gate, log f0
STATE_DIMS = 20


def segment_noise(planner: "Planner", tau: float, seed: int | None = None) -> torch.Tensor | None:
    """Sampling from the planner's prior after a decode: one standard normal draw per segment and state dimension,
    spread over the segment's frames (smooth, no frame jitter), times the predicted scale and the temperature tau.
    Returns [B, F, 20] (normalised state units) or None without a scale head."""
    if planner.last_log_scale is None or tau <= 0:
        return None
    w = planner.last_assign
    g = torch.Generator(device=w.device)
    if seed is not None:
        g.manual_seed(seed)
    eps = torch.randn(w.shape[0], w.shape[2], STATE_DIMS, device=w.device, generator=g)
    return tau * planner.last_log_scale.exp() * (w @ eps)
