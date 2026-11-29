"""Differentiable port of `AirwayNetwork::linear_elements` (areas/lengths -> lumped elements).

`hard=True` reproduces Rust exactly (clamps and hard open/closed thresholds). `hard=False`
swaps them for smooth versions (softplus floors, sigmoid gates on log-area) so gradients
reach closed or nearly closed sections.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

RHO = 1.14e-3
C_SOUND = 35000.0
MU = 1.86e-4
RHO_C2 = RHO * C_SOUND * C_SOUND
PI = torch.pi


@dataclass
class Static:
    """Per-body constants of the network (from the exporter's `inputs`)."""

    a: torch.Tensor  # [NB] long, branch endpoints
    b: torch.Tensor
    is_series: torch.Tensor  # [NB] bool
    port_len: torch.Tensor
    port_half: torch.Tensor  # bool
    port_slit: torch.Tensor
    port_extra_r: torch.Tensor
    wall_perim: torch.Tensor  # [N]
    visc_f: torch.Tensor
    has_wall: torch.Tensor  # bool
    rad_nodes: torch.Tensor  # [R] long
    visc: float
    closed_area: float
    min_node_area: float

    @classmethod
    def from_dump(cls, d: dict, dtype=torch.float64, device=None) -> "Static":
        i = d["samples"][0]["inputs"]
        t = d["topology"]
        f = lambda x: torch.tensor(x, dtype=dtype, device=device)
        lng = lambda x: torch.tensor(x, dtype=torch.long, device=device)
        bl = lambda x: torch.tensor(x, dtype=torch.bool, device=device)
        visc = (RHO * MU * i["viscous_omega"] / 2.0) ** 0.5 * i["viscous_scale"]
        return cls(
            a=lng(t["a"]), b=lng(t["b"]), is_series=bl([k == 0 for k in i["b_kind"]]),
            port_len=f(i["port_len"]), port_half=bl(i["port_half"]), port_slit=f(i["port_slit"]),
            port_extra_r=f(i["port_extra_r"]), wall_perim=f(i["wall_perim"]),
            visc_f=f(i["visc_f"]), has_wall=bl(i["has_wall"]), rad_nodes=lng(t["rad_nodes"]),
            visc=visc, closed_area=i["closed_area"], min_node_area=i["min_node_area"],
        )


def _smax(x: torch.Tensor, floor: float, hard: bool, beta: float = 50.0) -> torch.Tensor:
    """max(x, floor), or a smooth version that keeps a gradient below the floor."""
    if hard:
        return x.clamp_min(floor)
    return floor + F.softplus(x - floor, beta=beta / max(floor, 1e-3))


def _gate(x: torch.Tensor, thresh: float, hard: bool, sharp: float) -> torch.Tensor:
    """1 where x >= thresh. Soft: sigmoid in log-area."""
    if hard:
        return (x >= thresh).to(x.dtype)
    return torch.sigmoid(sharp * (torch.log(x.clamp_min(1e-9)) - torch.log(torch.tensor(thresh, dtype=x.dtype))))


def linear_elements(
    st: Static,
    area: torch.Tensor,  # [B, N] node areas (target geometry)
    dx: torch.Tensor,  # [B, N] section lengths
    port_area: torch.Tensor,  # [B, NB] port areas (ignored for series branches)
    hard: bool = True,
    sharp: float = 4.0,
):
    """Returns dict with l, r, gate [B,NB]; c, wall_area [B,N]; rad_area [B,R]."""
    ia_all = 1.0 / _smax(area, 1e-6, hard)  # [B, N]
    A, Bn = st.a, st.b
    ia, ib = ia_all[:, A], ia_all[:, Bn]
    dxa, dxb = dx[:, A], dx[:, Bn]
    aa, ab = area[:, A], area[:, Bn]
    half = 0.5 * RHO * (dxa * ia + dxb * ib)

    # series branches
    def visc_term(k_idx, a_k, dx_k, ia_k):
        return st.wall_perim[k_idx] * dx_k * torch.sqrt(a_k.clamp_min(1e-12)) * ia_k * ia_k * st.visc_f[k_idx]

    l_ser = half
    r_ser = 0.5 * st.visc * (visc_term(A, aa, dxa, ia) + visc_term(Bn, ab, dxb, ib))
    g_ser = _gate(torch.minimum(aa, ab), st.closed_area, hard, sharp)

    # port branches
    ap = port_area
    ip = 1.0 / _smax(ap, 1e-6, hard)
    sap = torch.sqrt(ap.clamp_min(1e-12))
    l_port = RHO * st.port_len * ip + st.port_half.to(area.dtype) * half
    slit = st.port_slit
    r_slit = 12.0 * MU * st.port_len * slit**2 * ip**3
    r_tube = st.visc * 2.0 * PI**0.5 * st.port_len * sap * ip**2
    r_port = torch.where(slit > 0, r_slit, r_tube) + st.port_extra_r
    g_port = _gate(ap, st.closed_area, hard, sharp)

    s = st.is_series
    l = torch.where(s, l_ser, l_port)
    r = torch.where(s, r_ser, r_port)
    gate = torch.where(s, g_ser, g_port)

    a_fl = _smax(area, st.min_node_area, hard)
    c = a_fl * dx / RHO_C2
    wall_area = st.has_wall.to(area.dtype) * st.wall_perim * torch.sqrt(a_fl) * dx
    rad_area = _smax(area[:, st.rad_nodes], 1e-4, hard)
    return dict(l=l, r=r, gate=gate, c=c, wall_area=wall_area, rad_area=rad_area)
