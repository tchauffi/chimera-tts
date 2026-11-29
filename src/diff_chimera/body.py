"""Speaker bodies: the engine's HumanBody (anatomy/human.rs) and how the fixed airway scales with it, in torch.

The engine's body has four anatomy fields (scale, pharynx, tongue_radius, lip_width), which set the vocal tract's
geometry (GeomNet v2 takes them as inputs), and two source fields (fold_length, open_phase). The fixed airway (trachea,
nasal tract, fossa, sinus, ports) depends on `scale` (k) only, by exact power laws measured from the engine's own dumps
(scripts/body_scaling.py -> data/body_scaling.json): node areas ~ k^2, section and port lengths ~ k, port areas ~ k^2,
extra port resistances ~ k^-2, the lungs node and the lung port's length fixed. Torch keeps the male airway's node counts
for every body (18 + 18 tract sections) and scales the sizes, which is exactly what the engine computes when it is
built at 96/k kHz (same node counts); the presets at 96 kHz differ only by the engine's coarser time-domain grid.
"""
from __future__ import annotations

import dataclasses
import json

import torch

ANATOMY = ("scale", "pharynx", "tongue_radius", "lip_width")
SOURCE = ("fold_length", "open_phase")
PRESETS = {
    "male": dict(scale=1.0, pharynx=1.0, tongue_radius=2.25, lip_width=4.6, fold_length=1.0, open_phase=0.0),
    "female": dict(scale=0.9, pharynx=0.88, tongue_radius=2.2, lip_width=4.4, fold_length=0.67, open_phase=0.13),
    "child": dict(scale=0.74, pharynx=0.8, tongue_radius=2.15, lip_width=4.0, fold_length=0.35, open_phase=0.13),
}
# anatomy ranges GeomNet v2 is trained on (the presets' span with a margin)
ANATOMY_LO = dict(scale=0.70, pharynx=0.76, tongue_radius=2.10, lip_width=3.8)
ANATOMY_HI = dict(scale=1.10, pharynx=1.06, tongue_radius=2.32, lip_width=4.9)


def mix(female: float = 0.0, child: float = 0.0) -> dict:
    """BodyMix::body(): the presets blended by weight (male (1-c)(1-f), female (1-c) f, child c)."""
    w = {"male": (1 - child) * (1 - female), "female": (1 - child) * female, "child": child}
    return {k: sum(w[b] * PRESETS[b][k] for b in w) for k in ANATOMY + SOURCE}


def anatomy_tensor(body: dict, device=None, dtype=torch.float32) -> torch.Tensor:
    return torch.tensor([body[k] for k in ANATOMY], device=device, dtype=dtype)


_SCALING = None


def scaling(path: str = "data/body_scaling.json") -> dict:
    global _SCALING
    if _SCALING is None:
        _SCALING = {k: torch.tensor(v, dtype=torch.float64) for k, v in json.load(open(path)).items()}
    return _SCALING


def _pow(k: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """k [B] ** e [n] -> [B, n] (exact 1 where the exponent is 0)."""
    return torch.exp(torch.log(k)[:, None] * e[None, :].to(k.dtype))


def scale_static(st, k: torch.Tensor):
    """The network's per-branch constants for bodies of scale k [B] (fields become [B, NB])."""
    s = scaling()
    dev = k.device
    return dataclasses.replace(
        st,
        port_len=st.port_len[None, :] * _pow(k, s["port_len"].to(dev)).to(st.port_len.dtype),
        port_slit=st.port_slit[None, :] * _pow(k, s["port_slit"].to(dev)).to(st.port_slit.dtype),
        port_extra_r=st.port_extra_r[None, :] * _pow(k, s["port_extra_r"].to(dev)).to(st.port_extra_r.dtype),
    )
