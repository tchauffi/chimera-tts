"""A differentiable physical renderer for CHIMERA speech, in torch: control tracks -> audio, with gradients all the way.

Pipeline (each stage a port or a calibrated approximation of the Rust engine, all differentiable):
  1. ArticDynamics: commanded control blend (value, weight per articulator, 100 Hz) -> realized articulators.
     Exact port of control/articulators.rs (critically damped 2nd order per articulator, semi-implicit Euler at the
     engine's 750 Hz control rate, the 0.05 base-posture weight, the bounded velum rule, the free tongue tip following
     the jaw and tongue body), run as an LTI filter by convolution (gesture speed multipliers are not modelled).
  2. Geometry: realized articulators -> tube areas and lengths (GeomNet, distilled from the exact geometry), or
     areas supplied directly (teacher forcing from the engine's dump).
  3. Tract acoustics: areas -> lumped elements -> complex transfer from the glottis to the radiated flow, per 10 ms
     frame (transfer.py, the exact frequency-domain network).
  4. Source: the engine's parametric glottal area pulse (sources/glottis.rs: raised-cosine opening, soft/sharp
     closing, effort, abduction, chink, closure; voicing gate), turned into flow with a quasi-static Bernoulli law,
     plus aspiration noise scaled by the flow.
  5. Synthesis: STFT of the source, times the frame's transfer and jw (the engine outputs d/dt of radiated flow),
     inverse STFT with overlap-add.
Calibrated against the FDTD engine (learnable gains, flow law, noise shape); see scripts/calibrate_renderer.py.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torchaudio

from .elements import Static, linear_elements
from .geomnet import A_MAX, A_MIN, ARTIC_KEYS, assemble
from .model import ChimeraVowel
from .transfer import C_SOUND, Topology, transfer_function

RHO = 1.14e-3
CM_H2O = 980.665
CTRL_HZ = 750.0  # the engine's control rate (64 x 2 internal samples at 96 kHz)
HZ = [10.0, 12.0, 12.0, 13.0, 13.0, 9.0, 9.0, 11.0, 11.0, 11.0, 10.0, 12.0, 8.0, 6.0, 6.0, 10.0, 9.0]  # ARTIC_SPECS
NEUTRAL17 = [0.6, 2.9, 6.85, 6.45, 7.3, 0.0, 0.0, 0.7, 0.2, 0.5, 0.0, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0]
I_JAW, I_TBX, I_TBY, I_TTX, I_TTY, I_VEL = 0, 1, 2, 3, 4, 11
BASE_W = 0.05


def rest_tip(jaw, tb_x, tb_y):
    """anatomy/human.rs rest_tip: the tongue tip behind the lower incisors, carried by the jaw, dragged by the body."""
    cx, cy, px, py = -2.5, 10.5, 6.45, 7.35
    ang = -jaw / 9.84
    dx, dy = px - cx, py - cy
    x = cx + dx * torch.cos(ang) - dy * torch.sin(ang)
    y = cy + dx * torch.sin(ang) + dy * torch.cos(ang)
    return x + 0.3 * (tb_x - 2.9), y + 0.35 * (tb_y - 6.85)


def _impulse(w: float, dt: float, n: int) -> np.ndarray:
    """Impulse response of x to the target for the engine's semi-implicit Euler step (state [x, v])."""
    A = np.array([[1 - dt * dt * w * w, dt * (1 - 2 * w * dt)], [-dt * w * w, 1 - 2 * w * dt]])
    B = np.array([dt * dt * w * w, dt * w * w])
    h = np.zeros(n); s = B.copy()
    for k in range(1, n):
        h[k] = s[0]; s = A @ s
    return h


class ArticDynamics(nn.Module):
    def __init__(self, taps: int = 600):
        super().__init__()
        hs = np.stack([_impulse(2 * math.pi * hz, 1 / CTRL_HZ, taps) for hz in HZ])
        self.register_buffer("h", torch.tensor(hs[:, ::-1].copy(), dtype=torch.float32)[:, None, :])  # flipped for conv1d
        self.register_buffer("lo", torch.tensor(A_MIN)); self.register_buffer("hi", torch.tensor(A_MAX))
        self.register_buffer("neutral", torch.tensor(NEUTRAL17))
        self.taps = taps

    def _filter(self, u, idx):
        """u [B, T, k] targets on the 750 Hz grid for articulators idx -> x [B, T, k] (starting at rest at neutral)."""
        x0 = self.neutral[idx]
        v = (u - x0).transpose(1, 2)  # [B, k, T]
        v = torch.nn.functional.pad(v, (self.taps - 1, 0))
        y = torch.nn.functional.conv1d(v, self.h[idx], groups=len(idx))
        return y.transpose(1, 2) + x0

    def target(self, val, w, base):
        bounded = (torch.minimum(torch.ones_like(w), w / 2) * (val - base)) + base
        blended = (base * BASE_W + val * w) / (BASE_W + w)
        t = torch.where(w > 0, blended, base)
        t = torch.cat([t[..., :I_VEL], torch.where(w[..., I_VEL:I_VEL + 1] > 0, bounded[..., I_VEL:I_VEL + 1], base[..., I_VEL:I_VEL + 1]), t[..., I_VEL + 1:]], -1)
        return torch.minimum(torch.maximum(t, self.lo), self.hi)

    def forward(self, val100, w100, frame_steps):
        """val100, w100 [B, F, 17]: commanded blend at the frames; frame_steps [F] long: each frame's control-step index.
        Returns realized articulators at the frames [B, F, 17]."""
        Bn, F, _ = val100.shape
        n_steps = int(frame_steps[-1].item()) + 1
        grid = torch.arange(n_steps, device=val100.device, dtype=val100.dtype)
        fs = frame_steps.to(val100.dtype)
        # linear interpolation of the commanded blend onto the 750 Hz grid
        j = torch.searchsorted(fs, grid).clamp(1, F - 1)
        a = ((grid - fs[j - 1]) / (fs[j] - fs[j - 1])).clamp(0, 1)[None, :, None]
        interp = lambda z: z[:, j - 1] * (1 - a) + z[:, j] * a
        val, w = interp(val100), interp(w100).clamp_min(0)
        base = self.neutral.expand(Bn, n_steps, 17)
        u = self.target(val, w, base)
        others = [i for i in range(17) if i not in (I_TTX, I_TTY)]
        x_o = self._filter(u[..., others], others)
        # the free tongue tip: its base target follows the jaw and tongue body as they move
        tx, ty = rest_tip(x_o[..., others.index(I_JAW)], x_o[..., others.index(I_TBX)], x_o[..., others.index(I_TBY)])
        base_tip = torch.stack([tx, ty], -1)
        tip_t = self.target(torch.cat([val[..., :I_TTX], val[..., I_TTX:I_TTY + 1], val[..., I_TTY + 1:]], -1), w,
                            torch.cat([base[..., :I_TTX], base_tip, base[..., I_TTY + 1:]], -1))[..., I_TTX:I_TTY + 1]
        x_t = self._filter(tip_t, [I_TTX, I_TTY])
        x = torch.cat([x_o[..., :I_TTX], x_t, x_o[..., I_TTX:]], -1)
        return x[:, frame_steps.long()]


def glottal_shape(ph, oq, skew, sharp):
    """sources/glottis.rs shape(): normalised area pulse (0..1) at cycle phase ph."""
    t = ph / oq
    s = skew.clamp(0.3, 0.9)
    rise = 0.5 - 0.5 * torch.cos(math.pi * t / s)
    u = ((t - s) / (1 - s)).clamp(0, 1)
    soft = 0.5 + 0.5 * torch.cos(math.pi * u)
    hard = torch.cos(0.5 * math.pi * u)
    fall = soft + (hard - soft) * sharp
    return torch.where(ph >= oq, torch.zeros_like(ph), torch.where(t < s, rise, fall))


def smoothstep(e0, e1, x):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


class Renderer(nn.Module):
    def __init__(self, ref: str = "data/ref.json", geomnet=None, sr: int = 24000, n_fft: int = 1024, hop: int = 240, device: str = "cuda"):
        super().__init__()
        import json
        self.dev = device
        self.sr, self.n_fft, self.hop = sr, n_fft, hop
        self.syn_sr = 2 * sr  # the source is built at 2x and decimated (sharp closures alias otherwise)
        self.vowel = ChimeraVowel(ref)
        d = json.load(open(ref))
        self.topo = Topology.from_dump(d, dtype=torch.float32, device=device)
        self.static = Static.from_dump(d, dtype=torch.float32, device=device)
        # frication: by reciprocity, one solve per radiator (unit flow at the lips / at the nostrils) gives the transfer
        # from a noise source at any node to the radiated flow
        self.topo_rad = [Topology.from_dump(d, dtype=torch.float32, device=device, inject=n) for n in d["topology"]["rad_nodes"]]
        m = d["meta"]
        self.register_buffer("sec_nodes", torch.tensor(list(range(m["ph_first"], m["ph_first"] + m["n_ph"])) + list(range(m["or_first"], m["or_first"] + m["n_or"]))))
        self.register_buffer("freqs_n", torch.linspace(0, sr / 2, 129))
        self.geomnet = geomnet
        self.dyn = ArticDynamics().to(device)
        self.register_buffer("freqs", torch.linspace(0, sr / 2, n_fft // 2 + 1))
        self.register_buffer("window", torch.hann_window(n_fft))
        self.resample = torchaudio.transforms.Resample(self.syn_sr, sr).to(device)
        # calibration (learned against the FDTD engine; initial values from the engine's constants)
        self.log_gain = nn.Parameter(torch.tensor(-9.0))        # output gain on d/dt radiated flow
        self.log_flow = nn.Parameter(torch.tensor(0.0))         # Bernoulli flow scale
        self.log_asp = nn.Parameter(torch.tensor(-4.0))         # aspiration noise level
        self.asp_shape = nn.Parameter(torch.zeros(8))           # aspiration spectral shape (8 bands, dB/10)
        self.src_tilt = nn.Parameter(torch.zeros(8))            # residual source spectral shape (8 bands, dB/10)
        self.log_fric = nn.Parameter(torch.tensor(-2.0))        # frication noise level
        self.fric_p = nn.Parameter(torch.tensor(1.0))           # frication strength ~ (flow)^p ...
        self.fric_q = nn.Parameter(torch.tensor(1.5))           # ... / (constriction area)^q
        self.fric_shape = nn.Parameter(torch.zeros(8))          # frication spectral shape (8 bands, dB/10)
        self.use_pressure_split = True
        # per-frame residual spectral correction (voiced path, noise path), bounded to +-12 dB, from articulators + source
        self.corr_net = nn.Sequential(nn.Linear(17 + 5, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 32))
        nn.init.zeros_(self.corr_net[-1].weight); nn.init.zeros_(self.corr_net[-1].bias)
        self.use_corr = False
        self.p_tau = nn.Parameter(torch.tensor(2.0))            # oral pressure build-up lag (frames, via softplus)
        self.skew_b = nn.Parameter(torch.tensor(0.0))           # global offsets of the glottal pulse's skew and closure
        self.sharp_b = nn.Parameter(torch.tensor(0.0))          # sharpness (0: the engine's 0.62 / 0.6), learnable on real speech
        self.oq_b = nn.Parameter(torch.tensor(0.0))             # global open-quotient offset (data/renderer_breathy.pt: +0.15)
        self.p_floor = nn.Parameter(torch.tensor(-1.0))         # minimum share of lung pressure kept at the glottis
        # airway losses (identity until calibrated, scripts/calibrate_losses.py): the physics' formants were 20-40 % too
        # narrow (scripts/diag_metallic.py), heard as a metallic ring
        self.log_rs = nn.Parameter(torch.tensor(0.0))           # log factor on the branch resistances
        self.log_rsq = nn.Parameter(torch.tensor(-9.0))         # log of the sqrt(f / 1 kHz) resistance term (~0 at init)
        self.log_wr = nn.Parameter(torch.tensor(0.0))           # log factor on the walls' resistance
        self.to(device)

    # ---------------------------------------------------------------- acoustics
    def _elements(self, area36, ph_len, or_len, velum, k=None):
        """Network elements for [N] frames; k [N] the body's scale (None: the male airway)."""
        if k is None:
            a, dx, p = assemble(self.vowel, area36.float(), ph_len.float(), or_len.float(), velum.float())
            return linear_elements(self.static, a, dx, p, hard=False)
        from .body import scale_static
        k = k.float()
        a, dx, p = assemble(self.vowel, area36.float(), ph_len.float(), or_len.float(), velum.float(), scale=k)
        return linear_elements(scale_static(self.static, k), a, dx, p, hard=False)

    def losses(self):
        return dict(r_scale=torch.exp(self.log_rs), r_sqrt=torch.exp(self.log_rsq), wall_scale=torch.exp(self.log_wr))

    def transfer(self, area36, ph_len, or_len, velum, k=None):
        """Complex transfer glottis -> radiated flow, per frame: [N] geometry -> [N, n_bins] complex."""
        el = self._elements(area36, ph_len, or_len, velum, k)
        f = self.freqs.clamp_min(20.0)
        return transfer_function(self.topo, el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], f, complex_out=True, losses=self.losses())

    def _band_matrix(self, n: int):
        f = self.freqs.clamp_min(50.0)
        centers = torch.tensor(np.geomspace(100, self.sr / 2, n), device=f.device, dtype=f.dtype)
        lf = torch.log(f)[:, None]; lc = torch.log(centers)[None, :]
        wgt = torch.relu(1 - (lf - lc).abs() / math.log(centers[1].item() / centers[0].item()))
        return wgt / wgt.sum(1, keepdim=True).clamp_min(1e-6)            # [bins, n]

    def residual(self, x, src, Ac):
        """Per-frame dB corrections [B, bins, F] for the voiced and the noise path (zero until trained)."""
        lo, hi = self.dyn.lo, self.dyn.hi
        z = torch.cat([2 * (x - lo) / (hi - lo) - 1, torch.stack([src["p_lung"] / 7000.0, src["f0"] / 200.0, src["abduction"] * 5, src["effort"],
                                                                  torch.log(Ac + 1e-3) / 5], -1)], -1)
        g = 12.0 * torch.tanh(self.corr_net(z) / 12.0 * 10.0)            # dB, bounded
        M = self._band_matrix(16)
        to_lin = lambda gg: torch.pow(10.0, torch.einsum("bfn,kn->bkf", gg, M) / 20.0)
        return to_lin(g[..., :16]), to_lin(g[..., 16:])

    def _tilt(self, body, slope_key, shelf_key=None):
        """A voice's coarse spectral knobs -> gain [B, bins, 1]: a slope in dB per octave around 1 kHz, and a high shelf
        (dB, a smooth step centred at 3 kHz); 1 when the body has none."""
        if body is None or slope_key not in body:
            return 1.0
        lf = torch.log2(self.freqs.clamp_min(50.0) / 1000.0)[None, :]                         # [1, bins]
        db = body[slope_key].float().reshape(-1, 1) * lf
        if shelf_key is not None and shelf_key in body:
            db = db + body[shelf_key].float().reshape(-1, 1) * torch.sigmoid((lf - math.log2(3.0)) / 0.25)
        return torch.pow(10.0, db / 20.0)[..., None]

    def _bands(self, params):
        """8 smooth bands over 0..sr/2 (raised cosines on a log-frequency axis) -> a gain curve [n_bins]."""
        f = self.freqs.clamp_min(50.0)
        centers = torch.tensor(np.geomspace(100, self.sr / 2, 8), device=f.device, dtype=f.dtype)
        lf = torch.log(f)[:, None]; lc = torch.log(centers)[None, :]
        wgt = torch.relu(1 - (lf - lc).abs() / math.log(centers[1].item() / centers[0].item()))
        wgt = wgt / wgt.sum(1, keepdim=True).clamp_min(1e-6)
        return torch.pow(10.0, (wgt @ (params * 10.0)) / 20.0)

    # ---------------------------------------------------------------- source
    # micro-variation of the voice (off by default; set on the instance): relative sd of cycle-scale pitch (jitter) and
    # amplitude (shimmer) perturbation, and of a slow pitch drift (~100 ms correlation)
    jitter = 0.0
    shimmer = 0.0
    drift = 0.0

    def source(self, f0, effort, abduction, closure, p_lung, n_frames, body=None, vq=None, asp=None):
        """Frame-rate source controls [B, F] -> glottal flow and aspiration noise at syn_sr [B, S].
        body: optional dict of [B] tensors (scale, fold_length, open_phase); default the male body.
        vq [B, F]: optional voice quality, -1 breathy .. 0 modal .. +1 pressed (open quotient, pulse skew, closure
        sharpness and aspiration move together, as along the LF model's Rd axis); asp [B, F]: optional log aspiration gain."""
        B = f0.shape[0]
        S = n_frames * self.hop * 2
        pos = (torch.arange(S, device=f0.device, dtype=f0.dtype) / self.syn_sr) / 0.01 - 1.0  # frame row k sits at (k+1)*10 ms
        i0 = pos.floor().clamp(0, n_frames - 1).long(); i1 = (i0 + 1).clamp(max=n_frames - 1)
        fr = (pos - pos.floor()).clamp(0, 1)
        up = lambda z: z[:, i0] * (1 - fr) + z[:, i1] * fr
        f0s, eff, abd, clo, pl = up(f0), up(effort), up(abduction), up(closure), up(p_lung).clamp_min(0)
        if self.jitter > 0 or self.drift > 0:
            jn = torch.randn(B, n_frames, device=f0.device, dtype=f0.dtype) * self.jitter
            if self.drift > 0:
                k = torch.ones(1, 1, 11, device=f0.device, dtype=f0.dtype) / 11.0
                dn = torch.nn.functional.conv1d(torch.nn.functional.pad(torch.randn(B, 1, n_frames + 10, device=f0.device, dtype=f0.dtype), (0, 0)), k)[:, 0]
                jn = jn + dn * self.drift * (11 ** 0.5)
            f0s = f0s * (1 + up(jn))
        phase = torch.remainder(torch.cumsum(f0s / self.syn_sr, 1), 1.0)
        if body is None:
            k = fold = torch.ones(B, 1, device=f0.device, dtype=f0.dtype); oph = torch.zeros_like(k)
        else:
            k, fold, oph = (body[n].to(f0.dtype).reshape(B, 1) for n in ("scale", "fold_length", "open_phase"))
        # human_voice.rs apply_source: open quotient + the body's open phase; peak area 0.17 * fold_length * scale;
        # the posterior chink scales with the body's area (k^2)
        q = torch.zeros_like(f0s) if vq is None else up(vq.to(f0s.dtype)).clamp(-1, 1)
        vsrc = lambda n: body[n].to(f0.dtype).reshape(B, 1) if (body is not None and n in body) else 0.0   # per-voice source knobs
        oq = (0.62 - 0.18 * (eff - 0.5) + oph - 0.15 * q + self.oq_b + vsrc("src_oq")).clamp(0.25, 0.98)
        pulse = glottal_shape(phase, oq, 0.62 + 0.12 * q + self.skew_b + vsrc("src_skew"), (0.6 + 0.35 * q + self.sharp_b + vsrc("src_sharp")).clamp(0, 1))
        amp = 0.16 * (0.45 + 0.75 * eff) * fold * k
        if self.shimmer > 0:
            amp = amp * (1 + up(torch.randn(B, n_frames, device=f0.device, dtype=f0.dtype)) * self.shimmer)
        statics = (abd + 0.006 * k * k) * (1 - 0.92 * clo)
        # voicing gate (sources/glottis.rs): transglottal pressure above threshold, folds adducted, not held shut
        thr = 2.5 * CM_H2O
        gate = smoothstep(0.8 * thr, 1.6 * thr, pl) * (1 - smoothstep(0.08, 0.22, abd)) * (1 - clo)
        area = amp * gate * pulse + statics
        flow = area * torch.sqrt(2 * pl / RHO + 1e-6) * torch.exp(self.log_flow)
        noise = torch.randn_like(flow) * (flow * 1e-3) ** 2 * torch.exp(self.log_asp + vsrc("src_asp"))
        if vq is not None:  # breathier voice, more aspiration
            noise = noise * torch.exp(-0.8 * q)
        if asp is not None:
            noise = noise * torch.exp(up(asp.to(f0s.dtype)).clamp(-3, 3))
        return flow, noise

    # ---------------------------------------------------------------- constriction and pressure
    @staticmethod
    def constriction(geom):
        """Soft location (weights over the 36 sections) and area of the narrowest point [B, F, 36], [B, F]."""
        A = geom["area_min"] if geom.get("area_min") is not None else geom["area36"]
        A = A.float()
        q = torch.softmax(-torch.log(A + 1e-3) / 0.25, -1)
        return q, (q * A).sum(-1)

    @staticmethod
    def glottal_opening(src):
        """Mean glottal area over a cycle (static opening + mean of the voiced pulse) [B, F]."""
        eff, abd, clo = src["effort"], src["abduction"], src["closure"]
        return (abd + 0.006) * (1 - 0.92 * clo) + 0.16 * (0.45 + 0.75 * eff) * 0.3 * (1 - smoothstep(0.08, 0.22, abd)) * (1 - clo)

    def transglottal(self, geom, src):
        """Quasi-static series Bernoulli split of the lung pressure between the glottis and the narrowest constriction:
        an oral closure takes the pressure away from the glottis (voicing stops), an open tract leaves it all there."""
        _, Ac = self.constriction(geom)
        Ag = self.glottal_opening(src)
        ratio = Ac**2 / (Ag**2 + Ac**2 + 1e-8)                          # [B, F] share of the pressure left at the glottis
        # oral pressure builds with the walls' compliance, not at once: first-order lag (learnable time constant, frames)
        tau = 0.5 + torch.nn.functional.softplus(self.p_tau)             # frames of 10 ms
        k = torch.arange(30, device=ratio.device, dtype=ratio.dtype)
        kern = torch.exp(-k / tau); kern = (kern / kern.sum()).flip(0)[None, None, :]
        lagged = torch.nn.functional.conv1d(torch.nn.functional.pad((1 - ratio)[:, None, :], (29, 0), value=0.0), kern)[:, 0]
        floor = torch.sigmoid(self.p_floor)                              # part of the pressure the glottis always keeps
        return src["p_lung"].clamp_min(0) * (1 - (1 - floor) * lagged)

    # ---------------------------------------------------------------- frication
    def frication(self, geom, src, Bn, F):
        """Turbulence noise at the narrowest constriction: per-frame magnitude envelope over the STFT bins [B, bins, F].

        The constriction is a soft minimum over the 36 sections' minimum areas; the flow through it a series Bernoulli law
        between the glottal opening and the constriction; the source sits two sections downstream (where the jet hits),
        and its transfer to the radiated flow comes from the radiator-rooted solves (reciprocity)."""
        q, Ac = self.constriction(geom)                                  # [B, F, 36], [B, F]
        q_inj = torch.cat([q[..., :1] * 0, q[..., :1] * 0, q[..., :-2]], -1)  # two sections downstream
        q_inj = torch.cat([q_inj[..., :-1], q_inj[..., -1:] + q[..., -2:].sum(-1, keepdim=True)], -1)
        pl = src["p_lung"].clamp_min(0)
        Ag = self.glottal_opening(src)
        U = torch.sqrt(2 * pl / RHO + 1e-6) / torch.sqrt(1 / (Ag + 1e-4) ** 2 + 1 / (Ac + 1e-4) ** 2)
        amp = torch.exp(self.log_fric) * (U * 1e-3).clamp_min(1e-8) ** torch.nn.functional.softplus(self.fric_p) / (Ac + 0.05) ** torch.nn.functional.softplus(self.fric_q)
        # transfer from each section to the radiated flow (both radiators), on a coarse grid
        kk = geom.get("k")
        el = self._elements(geom["area36"].reshape(Bn * F, 36), geom["ph_len"].reshape(-1), geom["or_len"].reshape(-1), geom["velum"].reshape(-1),
                            None if kk is None else kk.reshape(-1))
        f = self.freqs_n.clamp_min(20.0)
        w = 2 * math.pi * f[None, :]
        T = 0
        for r, topo in enumerate(self.topo_rad):
            P = transfer_function(topo, el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], f, return_nodes=True, losses=self.losses())[..., self.sec_nodes]
            ra = el["rad_area"][:, r][:, None]
            lr = (8.0 * RHO) / (3.0 * math.pi * torch.sqrt(math.pi * ra)); rr = (128.0 * RHO * C_SOUND) / (9.0 * math.pi ** 2 * ra)
            T = T + P * (1.0 / rr + 1.0 / (1j * w * lr))[..., None]
        power = ((T.abs() ** 2) * q_inj.reshape(Bn * F, 1, 36)).sum(-1)  # [B*F, 129]
        mag = torch.sqrt(power + 1e-20).reshape(Bn, F, -1)
        # coarse grid -> STFT bins (linear interpolation in frequency)
        pos = self.freqs / (self.sr / 2) * 128
        i0 = pos.floor().long().clamp(0, 127); fr = (pos - i0).clamp(0, 1)
        mag = mag[..., i0] * (1 - fr) + mag[..., i0 + 1] * fr
        return (mag * amp[..., None]).transpose(1, 2) * self._bands(self.fric_shape)[None, :, None]

    # ---------------------------------------------------------------- render
    def render(self, geom: dict, src: dict) -> torch.Tensor:
        """geom: area36 [B,F,36], ph_len, or_len, velum [B,F]; src: f0, effort, abduction, closure, p_lung [B,F].
        Returns audio [B, F*hop] at sr (d/dt radiated flow x gain)."""
        Bn, F = geom["ph_len"].shape
        kk = geom.get("k")
        H = self.transfer(geom["area36"].reshape(Bn * F, 36), geom["ph_len"].reshape(-1), geom["or_len"].reshape(-1), geom["velum"].reshape(-1),
                          None if kk is None else kk.reshape(-1))
        H = H.reshape(Bn, F, -1)
        H = torch.cat([H[:, :1], H[:, :-1]], 1)  # STFT frame j (centred at j*10 ms) <- row j-1 (at j*10 ms)
        p_drive = self.transglottal(geom, src) if self.use_pressure_split else src["p_lung"]
        body = geom.get("body")
        flow, noise = self.source(src["f0"], src["effort"], src["abduction"], src["closure"], p_drive, F, body, src.get("vq"), src.get("asp"))
        flow, noise = self.resample(flow), self.resample(noise)
        spec = lambda x: torch.stft(x, self.n_fft, self.hop, window=self.window, center=True, return_complex=True)  # [B, bins, F+1]
        Sf = spec(flow)[..., :F] * self._bands(self.src_tilt)[None, :, None] * self._tilt(body, "src_tilt", "src_shelf")
        Sn = spec(noise)[..., :F] * self._bands(self.asp_shape)[None, :, None] * self._tilt(body, "src_asp_tilt")
        jw = (2j * math.pi * self.freqs)[None, :, None]
        cv = cn = 1.0
        if self.use_corr and geom.get("x") is not None:
            _, Ac = self.constriction(geom)
            cv, cn = self.residual(geom["x"].float(), src, Ac)
            shift = lambda c: torch.cat([c[..., :1], c[..., :-1]], -1)              # same frame alignment as H
            cv, cn = shift(cv), shift(cn)
        Y = (Sf + Sn) * H.transpose(1, 2) * jw * torch.exp(self.log_gain) * cv
        if geom.get("area_min") is not None:
            env = self.frication(geom, src, Bn, F)                                   # [B, bins, F]
            env = torch.cat([env[..., :1], env[..., :-1]], -1)                       # same frame alignment as H
            white = spec(torch.randn(Bn, F * self.hop, device=env.device))[..., :F]
            if body is not None and "src_fric" in body:  # the voice's frication level and tilt
                env = env * torch.exp(body["src_fric"].float()).reshape(-1, 1, 1) * self._tilt(body, "src_fric_tilt")
            Y = Y + white * env * jw * torch.exp(self.log_gain) * cn
        Y = torch.cat([Y, torch.zeros_like(Y[..., :1])], -1)
        y = torch.istft(Y, self.n_fft, self.hop, window=self.window, center=True, length=F * self.hop)
        if body is not None:  # human_voice.rs: smaller bodies' output level ramps down to 0.875 at the female's scale
            k = body["scale"].to(y.dtype)[:, None]
            y = y * torch.where(k >= 1.0, torch.ones_like(k), 0.875 + 0.125 * ((k - 0.9) / 0.1).clamp(0, 1))
        return y

    def geometry(self, x, body=None):
        """Realized articulators [B, F, 17] -> geometry dict via GeomNet. body: optional dict of [B] tensors with the
        anatomy (scale, pharynx, tongue_radius, lip_width; needs GeomNet v2) -> the fixed airway is scaled too."""
        if body is None:
            o = self.geomnet(x)
            return dict(area36=o["area"], ph_len=o["ph_len"], or_len=o["or_len"], velum=x[..., 11], area_min=o["area_min"], x=x)
        from .body import ANATOMY
        assert getattr(self.geomnet, "n_body", 0), "a body needs GeomNet v2 (data/geomnet_body.pt)"
        anat = torch.stack([body[n].to(x.dtype) for n in ANATOMY], -1)[:, None, :]       # [B, 1, 4]
        o = self.geomnet(x, anat)
        k = body["scale"].to(x.dtype)[:, None].expand(x.shape[0], x.shape[1])
        return dict(area36=o["area"], ph_len=o["ph_len"], or_len=o["or_len"], velum=x[..., 11], area_min=o["area_min"], x=x, k=k, body=body)


def mel_fn(sr: int = 24000, device: str = "cuda"):
    m = torchaudio.transforms.MelSpectrogram(sr, n_fft=1024, hop_length=240, n_mels=80, f_min=40, f_max=sr / 2, power=1.0).to(device)
    return lambda x: torch.log(m(x) + 1e-5)


class SourceDynamics(nn.Module):
    """Commanded source controls -> realized glottis state, port of HumanVoice::control (voice/human_voice.rs):
    abduction and closure from the score's blend, the breath gate (fast attack, slower release, a score's own release
    while its breath gesture is recent), effort from the applied pressure, and the pitch glide toward the score's f0.
    Runs at the 100 Hz frame rate with exact first-order discretisation (the engine steps at 750 Hz)."""

    def __init__(self, base_abduction: float, pressure_cmh2o: float, base_f0: float = 110.0, k2=1.0):
        super().__init__()
        self.base_abduction, self.pressure, self.base_f0 = base_abduction, pressure_cmh2o, base_f0
        self.k2 = k2  # the body's scale squared (a number or [B, 1]): abduction is an area

    def forward(self, cmd: dict, dt: float = 0.01):
        """cmd: value/weight [B, F] for 'abduction', 'closure', 'breath', 'f0'. Returns dict f0, abduction, closure, effort, gate, p_lung."""
        act = lambda w: torch.clamp(w / 2, max=1.0) * (w > 0)
        abd = (self.base_abduction + cmd["abduction_v"] * act(cmd["abduction_w"])) * self.k2
        clo = torch.clamp(cmd["closure_v"] * act(cmd["closure_w"]), min=0.0)
        bw = cmd["breath_w"]
        breath_act = torch.clamp(bw, max=1.0) * (bw > 0)
        goal = cmd["breath_v"] * breath_act                       # performer's own gate is 0 in speech
        f0w = cmd["f0_w"]
        base = torch.as_tensor(self.base_f0, device=f0w.device, dtype=f0w.dtype).expand_as(f0w)  # a number, or [B, 1]
        f0_t = torch.where(f0w > 0, (base * 0.02 + cmd["f0_v"] * f0w) / (0.02 + f0w), base).clamp_min(30.0)  # a learned value can stray below 0
        B, F = goal.shape
        gate = torch.zeros(B, device=goal.device, dtype=goal.dtype)
        logf0 = torch.log(f0_t[:, 0])
        hold = torch.zeros(B, device=goal.device, dtype=goal.dtype)
        gates, f0s = [], []
        a_att, a_rel_score, a_rel = 1 - math.exp(-dt / 0.025), 1 - math.exp(-dt / 0.02), 1 - math.exp(-dt / 0.07)
        a_f0 = 1 - math.exp(-dt / 0.03)
        for k in range(F):
            hold = torch.where(breath_act[:, k] > 0, torch.full_like(hold, 0.15), (hold - dt).clamp_min(0))
            g = goal[:, k]
            a = torch.where(g > gate, torch.full_like(gate, a_att), torch.where(hold > 0, torch.full_like(gate, a_rel_score), torch.full_like(gate, a_rel)))
            gate = gate + (g - gate) * a
            logf0 = logf0 + (torch.log(f0_t[:, k]) - logf0) * a_f0
            gates.append(gate); f0s.append(torch.exp(logf0))
        gate = torch.stack(gates, 1); f0 = torch.stack(f0s, 1)
        effort = ((self.pressure * gate).abs() - 2.2).div(10.0).clamp(0, 1)
        return dict(f0=f0, abduction=abd, closure=clo, effort=effort, gate=gate, p_lung=self.pressure * gate * CM_H2O)


def load_calibration(r: "Renderer", path: str = "data/renderer_calib_v4.pt") -> "Renderer":
    """Load the calibrated parameters (scripts/calibrate_renderer.py) into a Renderer."""
    sd = torch.load(path, weights_only=True)
    with torch.no_grad():
        for n, p in r.named_parameters():
            if n in sd:
                p.copy_(sd[n].to(p.device))
    r.use_corr = any(k.startswith("corr_net.") for k in sd)
    return r


def apply_losses(r: "Renderer", path: "str | None") -> "Renderer":
    """Copy only the airway-loss parameters (log_rs, log_rsq, log_wr) of a calibration file into a renderer (None: as is)."""
    if path:
        sd = torch.load(path, weights_only=True)
        with torch.no_grad():
            for n in ("log_rs", "log_rsq", "log_wr"):
                if n in sd:
                    getattr(r, n).copy_(sd[n].to(getattr(r, n).device))
    return r


class Pipeline(nn.Module):
    """Commanded control tracks -> audio, fully differentiable: ArticDynamics + SourceDynamics + GeomNet + Renderer."""

    def __init__(self, renderer: "Renderer", base_abduction: float = 0.0022, pressure: float = 7.2):
        super().__init__()
        self.r = renderer
        self.base_abduction, self.pressure = base_abduction, pressure

    def forward(self, values, weights, t, base_f0, body=None, extra=None):
        """values, weights [B, F, 22] (ControlKey order); t [F] frame times (s); base_f0 [B]; body: optional dict of [B]
        tensors (body.py: anatomy + fold_length, open_phase; default male; per-voice source knobs src_* if given);
        extra: optional per-frame source knobs [B, F] (planner.extras_of: vq, asp, press) -> audio [B, F*hop]."""
        steps = torch.round(t * CTRL_HZ).long()
        x = self.r.dyn(values[..., :17], weights[..., :17], steps)
        k2 = 1.0 if body is None else (body["scale"].to(values.dtype) ** 2)[:, None]
        sd = SourceDynamics(self.base_abduction, self.pressure, base_f0[:, None], k2)
        names = ("abduction", "closure", "breath", "f0")
        src = sd({f"{c}_v": values[..., 17 + i] for i, c in enumerate(names)} | {f"{c}_w": weights[..., 17 + i] for i, c in enumerate(names)})
        if extra:
            src = dict(src)
            for k in ("vq", "asp"):
                if k in extra:
                    src[k] = extra[k]
            if "press" in extra:  # per-frame lung pressure, as s2s.state_to_src
                pr = self.pressure * torch.exp(extra["press"])
                src["effort"] = ((pr * src["gate"]).abs() - 2.2).div(10.0).clamp(0, 1); src["p_lung"] = pr * src["gate"] * CM_H2O
        geom = self.r.geometry(x, body)
        return self.r.render(geom, src), x, src
