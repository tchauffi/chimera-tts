"""Voice autoencoder through the physics: speech -> (voice latent z, per-frame articulatory and source state) -> speech.

  SpeakerEncoder   mel + WavLM features of an utterance (+ its pitch statistics: log median f0 / 110 Hz and log of the
                   10-90% range) -> z (attentive statistics pooling): who is speaking and how
  VoiceMap         z -> the body's 6 physical parameters (anatomy: scale, pharynx, tongue_radius, lip_width; source:
                   fold_length, open_phase), each squashed into a plausible range
  FrameEncoder     the S2S encoder (s2s.py) conditioned on z and the body: per-frame articulators, f0, abduction, gate
  (VAE mode)       the speaker encoder also gives log-variances: z ~ N(mu, sigma) while training, KL to N(0, I) with
                   free bits; encode_voice returns the mean unless sample=True
  ZCritic          the adversarial prior: a small discriminator between z and N(0, I) (an adversarial autoencoder), so
                   z can be sampled and interpolated to make new voices

Decoding is the body-conditioned renderer (renderer.py with GeomNet v2): resynthesize(renderer, state, body).
Imitating a voice = encoding a reference recording to z (optionally refined by analysis-by-synthesis), then speaking any
text with that body (the TTS planner conditioned on it).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .body import ANATOMY, SOURCE
from .s2s import S2SEncoder, state_to_src

VOICE_KEYS = ANATOMY + SOURCE
# per-voice source knobs (VoiceMap with vsrc=True), each tanh-bounded around the renderer's global setting (0 = it):
# glottal pulse skew / closure sharpness / open-quotient offsets, source tilt (dB per octave around 1 kHz) and a high
# shelf above ~3 kHz (dB), aspiration level (log) and tilt, frication level (log) and tilt
VSRC_KEYS = ["src_skew", "src_sharp", "src_oq", "src_tilt", "src_shelf", "src_asp", "src_asp_tilt", "src_fric", "src_fric_tilt"]
VSRC_RANGE = dict(src_skew=0.12, src_sharp=0.35, src_oq=0.15, src_tilt=4.0, src_shelf=8.0, src_asp=1.5, src_asp_tilt=4.0, src_fric=1.5, src_fric_tilt=4.0)
V_LO = dict(scale=0.70, pharynx=0.76, tongue_radius=2.10, lip_width=3.8, fold_length=0.25, open_phase=0.0)
V_HI = dict(scale=1.10, pharynx=1.06, tongue_radius=2.32, lip_width=4.9, fold_length=1.15, open_phase=0.2)


def voice_norm(body: dict) -> torch.Tensor:
    """Body dict of [B] tensors -> [B, 6] in [-1, 1] over the plausible ranges."""
    return torch.stack([2 * (body[k] - V_LO[k]) / (V_HI[k] - V_LO[k]) - 1 for k in VOICE_KEYS], -1)


def pitch_stats(f0, voiced) -> torch.Tensor:
    """f0 [B, F] (Hz), voiced [B, F] bool -> [B, 2]: log(median / 110 Hz), log(p90 / p10) over voiced frames (0 if none)."""
    out = []
    for b in range(f0.shape[0]):
        v = f0[b][voiced[b]]
        if v.numel() < 5:
            out.append(torch.zeros(2, device=f0.device)); continue
        q = torch.quantile(v.float(), torch.tensor([0.1, 0.5, 0.9], device=f0.device))
        out.append(torch.stack([torch.log(q[1] / 110.0), torch.log(q[2] / q[0].clamp_min(1.0))]))
    return torch.stack(out)


class SpeakerEncoder(nn.Module):
    def __init__(self, n_mels: int = 80, n_ssl: int = 768, d: int = 256, z_dim: int = 16, n_pitch: int = 2, vae: bool = False):
        super().__init__()
        self.n_pitch, self.vae = n_pitch, vae
        self.mel = nn.Conv1d(n_mels, d, 5, padding=2)
        self.ssl = nn.Sequential(nn.LayerNorm(n_ssl), nn.Linear(n_ssl, d))
        self.conv = nn.Sequential(nn.GELU(), nn.Conv1d(d, d, 5, padding=2, dilation=1), nn.GELU(),
                                  nn.Conv1d(d, d, 5, padding=4, dilation=2), nn.GELU(), nn.Conv1d(d, d, 5, padding=8, dilation=4), nn.GELU())
        self.att = nn.Conv1d(d, 1, 1)
        self.out = nn.Sequential(nn.Linear(2 * d + n_pitch, d), nn.GELU(), nn.Linear(d, z_dim))
        if vae:  # log-variance head; starts at sigma = 0.14 (near the deterministic encoder it is initialised from)
            self.lv = nn.Linear(d, z_dim)
            nn.init.zeros_(self.lv.weight); nn.init.constant_(self.lv.bias, -4.0)

    def forward(self, mel, ssl, mask=None, pitch=None):
        """the voice latent's mean (the deterministic z)"""
        return self.dist(mel, ssl, mask, pitch)[0]

    def dist(self, mel, ssl, mask=None, pitch=None):
        """(mu, logvar); logvar is None without the VAE head"""
        h = self.mel(mel.transpose(1, 2)) + self.ssl(ssl).transpose(1, 2)
        h = self.conv(h)                                                     # [B, d, F]
        a = self.att(h)[:, 0]                                                # [B, F]
        if mask is not None:
            a = a.masked_fill(~mask, -1e4)
        w = torch.softmax(a, -1)[:, None, :]
        mu = (h * w).sum(-1); sd = torch.sqrt(((h - mu[..., None]) ** 2 * w).sum(-1) + 1e-5)
        parts = [mu, sd]
        if self.n_pitch:
            parts.append(torch.zeros(mu.shape[0], self.n_pitch, device=mu.device) if pitch is None else pitch)
        hid = self.out[:2](torch.cat(parts, -1))
        return self.out[2](hid), (self.lv(hid).clamp(-12.0, 4.0) if self.vae else None)


def kl_free_bits(mu, logvar, free: float = 0.25):
    """KL(N(mu, sigma) || N(0, I)) per dimension, averaged over the batch, each dimension at least `free` nats (free bits:
    the latent keeps that much information per dimension without paying for it). Returns (loss, raw KL per item)."""
    kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1)                       # [B, D]
    return torch.clamp(kl.mean(0), min=free).sum(), kl.sum(-1)


class VoiceMap(nn.Module):
    def __init__(self, z_dim: int = 16, d: int = 128, vsrc: bool = False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, len(VOICE_KEYS)))
        self.vsrc = vsrc
        if vsrc:  # the voice's own source settings; zero-initialised (the renderer's global ones)
            self.src = nn.Linear(d, len(VSRC_KEYS))
            nn.init.zeros_(self.src.weight); nn.init.zeros_(self.src.bias)

    def forward(self, z):
        hid = self.net[:4](z)
        u = torch.sigmoid(self.net[4](hid))
        out = {k: V_LO[k] + (V_HI[k] - V_LO[k]) * u[..., i] for i, k in enumerate(VOICE_KEYS)}
        if self.vsrc:
            v = torch.tanh(self.src(hid))
            out.update({k: VSRC_RANGE[k] * v[..., i] for i, k in enumerate(VSRC_KEYS)})
        return out


class FrameEncoder(S2SEncoder):
    """S2SEncoder whose hidden state is shifted by the voice (z and the normalised body). With n_extra = 2 it also
    predicts per-frame voice quality vq (-1 breathy .. +1 pressed) and a log aspiration gain asp (renderer.source);
    with n_extra = 3 also a log lung-pressure factor press (loudness / effort, s2s.state_to_src), within +-0.7."""

    def __init__(self, z_dim: int = 16, n_extra: int = 0, **kw):
        super().__init__(**kw)
        d = self.out[1].in_features
        self.cond = nn.Linear(z_dim + len(VOICE_KEYS), d)
        self.n_extra = n_extra
        if n_extra:
            old = self.out[1]
            self.out[1] = nn.Linear(d, old.out_features + n_extra)

    def forward(self, mel, ssl=None, mask=None, cond=None):
        h = self.mel_in(mel.transpose(1, 2)).transpose(1, 2)
        if self.use_ssl:
            h = h + self.ssl_in(ssl)
        if cond is not None:
            h = h + self.cond(cond)[:, None, :]
        h = h + nn.functional.gelu(self.pos(h.transpose(1, 2))).transpose(1, 2)
        h = self.tr(h, src_key_padding_mask=None if mask is None else ~mask)
        z = self.out(h)
        x = self.lo + (self.hi - self.lo) * torch.sigmoid(z[..., :17])
        f0 = 110.0 * torch.exp(1.2 * torch.tanh(z[..., 17] / 1.2))
        st = dict(x=x, f0=f0, abduction=0.4 * torch.sigmoid(z[..., 18]), gate=torch.sigmoid(z[..., 19]), gate_logit=z[..., 19])
        if self.n_extra:
            st["vq"] = torch.tanh(z[..., 20]); st["asp"] = 2.0 * torch.tanh(z[..., 21] / 2.0)
        if self.n_extra >= 3:
            st["press"] = 0.7 * torch.tanh(z[..., 22] / 0.7)
        return st


class ZCritic(nn.Module):
    def __init__(self, z_dim: int = 16, d: int = 128):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(sn(nn.Linear(z_dim, d)), nn.LeakyReLU(0.2), sn(nn.Linear(d, d)), nn.LeakyReLU(0.2), sn(nn.Linear(d, 1)))

    def forward(self, z):
        return self.net(z)[..., 0]


class VoiceAE(nn.Module):
    def __init__(self, z_dim: int = 16, n_pitch: int = 2, n_extra: int = 0, vae: bool = False, vsrc: bool = False):
        super().__init__()
        self.z_dim, self.n_pitch, self.n_extra, self.vae, self.vsrc = z_dim, n_pitch, n_extra, vae, vsrc
        self.spk = SpeakerEncoder(z_dim=z_dim, n_pitch=n_pitch, vae=vae)
        self.vmap = VoiceMap(z_dim, vsrc=vsrc)
        self.frame = FrameEncoder(z_dim=z_dim, n_extra=n_extra)

    def encode_voice(self, mel, ssl, mask=None, pitch=None, sample: bool = False):
        mu, lv = self.spk.dist(mel, ssl, mask, pitch)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if (sample and lv is not None) else mu
        return z, self.vmap(z)

    def encode_dist(self, mel, ssl, mask=None, pitch=None):
        """(mu, logvar) of the voice latent (logvar None without the VAE head)"""
        return self.spk.dist(mel, ssl, mask, pitch)

    def forward(self, mel, ssl, mask=None, ref=None, z=None, pitch=None):
        """mel, ssl [B, F, .] of the utterance; ref: optional (mel, ssl, mask, pitch) of another clip of the same speaker to
        take the voice from; z: a given voice latent; pitch: [B, 2] pitch_stats of the utterance. Returns state, z, body."""
        if z is None:
            z, body = self.encode_voice(*(ref if ref is not None else (mel, ssl, mask, pitch)))
        else:
            body = self.vmap(z)
        st = self.frame(mel, ssl, mask, torch.cat([z, voice_norm(body)], -1))
        return st, z, body


def lowpass(y: torch.Tensor, sr: int = 24000, cut: float = 8000.0) -> torch.Tensor:
    """Remove everything above `cut` (a 16 kHz recording's band) with a short raised-cosine roll-off; y [B, S]."""
    Y = torch.fft.rfft(y, dim=-1)
    f = torch.fft.rfftfreq(y.shape[-1], 1.0 / sr).to(y.device)
    g = torch.clamp((cut - f) / 400.0 + 0.5, 0, 1)
    g = 0.5 - 0.5 * torch.cos(torch.pi * g)
    return torch.fft.irfft(Y * g, n=y.shape[-1], dim=-1)


def resynthesize(renderer, st: dict, body: dict) -> torch.Tensor:
    """State + body -> audio [B, F*240] at 24 kHz (GeomNet v2, scaled fixed airway, body source)."""
    src = state_to_src(st)
    for k in ("vq", "asp"):
        if k in st:
            src[k] = st[k]
    return renderer.render(renderer.geometry(st["x"], body), src)


def load_voice_ae(path: str, device: str = "cuda", n_extra: int | None = None, vae: bool | None = None, vsrc: bool | None = None) -> VoiceAE:
    """n_extra: build with that many extra per-frame outputs; a checkpoint without them gets zero-initialised rows
    (vq = asp = 0: exactly the checkpoint's behaviour). vae: build with the log-variance head (a checkpoint without it
    gets the head's initialisation, sigma = 0.14)."""
    ck = torch.load(path, weights_only=False, map_location=device)
    have = ck.get("n_extra", 0); want = have if n_extra is None else n_extra
    is_vae = ck.get("vae", False) if vae is None else vae
    is_vsrc = ck.get("vsrc", False) if vsrc is None else vsrc
    m = VoiceAE(ck.get("z_dim", 16), ck.get("n_pitch", 0), want, vae=is_vae, vsrc=is_vsrc).to(device)
    sd = dict(ck["state"])
    if want > have:
        for k in ("frame.out.1.weight", "frame.out.1.bias"):
            new = torch.zeros_like(m.state_dict()[k]); new[: sd[k].shape[0]] = sd[k]; sd[k] = new
    if is_vsrc and not ck.get("vsrc", False):   # per-voice source head: zero-initialised (the global settings)
        for k in ("vmap.src.weight", "vmap.src.bias"):
            sd[k] = m.state_dict()[k]
    if is_vae and not ck.get("vae", False):
        for k in ("spk.lv.weight", "spk.lv.bias"):
            sd[k] = m.state_dict()[k]
    m.load_state_dict(sd); m.eval()
    return m
