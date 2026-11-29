"""A differentiable, batched stand-in for the articulators -> tube geometry map, distilled from the exact geometry.

The exact geometry (tract.py, a port of human.rs) is per-posture Python with ray casting: exact but ~30 ms a posture,
too slow to run on every 10 ms frame of every utterance in training. GeomNet learns the same map from millions of exact
samples (exporter/src/bin/geom_batch.rs) and runs thousands of frames at once on the GPU.

Inputs: the engine's 17 articulators (ArticKey order), and in GeomNet v2 (n_body = 4) the body's anatomy (scale,
pharynx, tongue_radius, lip_width; body.py), trained on exporter/src/bin/geom_body.rs. Outputs: the 18 pharynx and 18 oral section areas, their
sub-section minima, and the two tube lengths. Areas are predicted as sqrt(area) through a ReLU, so a closure (area 0)
is exactly representable. The velum port is analytic: max(0, velum) * scale^2.
"""

from __future__ import annotations

import torch
import torch.nn as nn

# engine order (anatomy/human.rs ArticKey) and ranges (control/articulators.rs ARTIC_SPECS)
ARTIC_KEYS = ["jaw", "tb_x", "tb_y", "tt_x", "tt_y", "tt_curl", "root", "lip_ap", "lip_prot", "lip_width", "labiodental",
              "velum", "larynx", "epilarynx", "ventricular", "lateral", "dorsum"]
ENGINE_NAMES = ["jaw", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "lipAp", "lipProt", "lipWidth", "labiodental",
                "velum", "larynx", "epilarynx", "ventricular", "lateral", "dorsum"]
A_MIN = [-0.1, 1.0, 4.8, 3.5, 5.0, 0.0, -1.0, -0.4, -0.2, 0.0, 0.0, -0.25, -1.6, 0.0, 0.0, 0.0, 0.0]
A_MAX = [2.6, 4.8, 9.2, 8.0, 10.8, 1.0, 1.0, 2.4, 1.5, 1.0, 1.0, 1.4, 1.6, 1.0, 1.0, 1.0, 1.0]
N_PH = N_OR = 18
LEN_MEAN, LEN_STD = 9.0, 2.0


class GeomNet(nn.Module):
    def __init__(self, hidden: int = 512, depth: int = 4, n_body: int = 0):
        super().__init__()
        self.n_body = n_body
        self.register_buffer("lo", torch.tensor(A_MIN))
        self.register_buffer("hi", torch.tensor(A_MAX))
        if n_body:
            from .body import ANATOMY, ANATOMY_HI, ANATOMY_LO, PRESETS
            self.register_buffer("b_lo", torch.tensor([ANATOMY_LO[k] for k in ANATOMY]))
            self.register_buffer("b_hi", torch.tensor([ANATOMY_HI[k] for k in ANATOMY]))
            self.register_buffer("b_male", torch.tensor([PRESETS["male"][k] for k in ANATOMY]))
        layers, d = [], 17 + n_body
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, 2 * (N_PH + N_OR) + 2)

    def forward(self, x, body=None):
        """x [..., 17] articulators (+ body [..., 4] anatomy for v2; default male) -> dict of areas [..., 36],
        mins [..., 36], ph_len, or_len [...] (cm^2, cm)."""
        z = 2 * (x - self.lo) / (self.hi - self.lo) - 1
        if self.n_body:
            b = self.b_male.expand(*x.shape[:-1], -1) if body is None else body.expand(*x.shape[:-1], -1)
            z = torch.cat([z, 2 * (b - self.b_lo) / (self.b_hi - self.b_lo) - 1], -1)
        y = self.head(self.body(z))
        n = N_PH + N_OR
        sa = torch.relu(y[..., :n])
        smin = torch.minimum(torch.relu(y[..., n:2 * n]), sa)
        return dict(area=sa**2, area_min=smin**2, sqrt_area=sa, sqrt_min=smin,
                    ph_len=LEN_MEAN + LEN_STD * y[..., 2 * n], or_len=LEN_MEAN + LEN_STD * y[..., 2 * n + 1])


def assemble(model, area36, ph_len, or_len, velum, scale=1.0):
    """Batched network inputs (area [B,N], dx [B,N], port [B,NB]) from tube areas/lengths, like ChimeraVowel.network_inputs.

    scale: the body's scale k, a number or a tensor [B]. The fixed airway's areas, lengths and ports follow the engine's
    power laws in k (body.py, data/body_scaling.json); the male airway (k = 1) is the dump itself."""
    m = model.meta
    n_ph, n_or = m["n_ph"], m["n_or"]
    B = area36.shape[0]
    dt = area36.dtype
    base_area, base_dx, base_port = (t.to(area36.device, dt) for t in (model.base_area, model.base_dx, model.base_port))
    ex = lambda t: t.expand(B, -1)
    if isinstance(scale, torch.Tensor) or scale != 1.0:
        from .body import _pow, scaling
        s = scaling()
        k = torch.as_tensor(scale, device=area36.device, dtype=dt).reshape(-1).expand(B)
        base_area = base_area[None] * _pow(k, s["area"].to(area36.device))
        base_dx = base_dx[None] * _pow(k, s["dx"].to(area36.device))
        base_port = base_port[None] * _pow(k, s["port_area"].to(area36.device))
        dx_stable = m["dx_stable"] * k
        ex = lambda t: t
    else:
        k = torch.ones(B, device=area36.device, dtype=dt)
        base_area, base_dx, base_port = base_area[None], base_dx[None], base_port[None]
        dx_stable = m["dx_stable"]
    ph_sim = torch.maximum(ph_len, n_ph * dx_stable * torch.ones_like(ph_len))
    or_sim = torch.maximum(or_len, n_or * dx_stable * torch.ones_like(or_len))
    p0, o0, vp = m["ph_first"], m["or_first"], m["velum_port"]
    area = torch.cat([ex(base_area[:, :p0]), area36[:, :n_ph], ex(base_area[:, p0 + n_ph:o0]), area36[:, n_ph:], ex(base_area[:, o0 + n_or:])], 1)
    dx = torch.cat([ex(base_dx[:, :p0]), (ph_sim / n_ph)[:, None].expand(B, n_ph), ex(base_dx[:, p0 + n_ph:o0]),
                    (or_sim / n_or)[:, None].expand(B, n_or), ex(base_dx[:, o0 + n_or:])], 1)
    port = torch.cat([ex(base_port[:, :vp]), (torch.clamp(velum, min=0.0) * k * k)[:, None], ex(base_port[:, vp + 1:])], 1)
    return area, dx, port


def load_geomnet(path: str = "data/geomnet.pt", device: str = "cuda") -> GeomNet:
    ck = torch.load(path, weights_only=True, map_location=device)
    net = GeomNet(ck["hidden"], ck["depth"], ck.get("n_body", 0)).to(device)
    net.load_state_dict(ck["state"])
    return net.eval()
