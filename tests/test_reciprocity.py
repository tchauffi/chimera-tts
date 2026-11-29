"""Reciprocity: the glottis -> radiated-flow transfer equals the sum over radiators of (pressure at the glottal node for a
unit flow injected at that radiator) x (the radiator's admittance). Skin (wall) radiation is switched off here, since the
reciprocal form used by the renderer's noise sources covers the mouth and nose radiators only."""
import json
from pathlib import Path

import pytest
import torch

from diff_chimera.elements import Static, linear_elements
from diff_chimera.transfer import PI, RHO, C_SOUND, Topology, transfer_function

REF = Path(__file__).parent.parent / "data" / "ref.json"
pytestmark = pytest.mark.skipif(not REF.exists(), reason="run exporter first")


def test_reciprocity_matches_direct_transfer():
    d = json.load(open(REF))
    S = d["samples"][:20]
    g = lambda k: torch.tensor([s["inputs"][k] for s in S], dtype=torch.float64)
    st = Static.from_dump(d)
    el = linear_elements(st, g("area_target"), g("dx_target"), g("port_area_target"), hard=True)
    freqs = torch.linspace(50, 6000, 120, dtype=torch.float64)
    direct = Topology.from_dump(d)
    direct.wall_rad = torch.zeros_like(direct.wall_rad)
    args = (el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], freqs)
    h = transfer_function(direct, *args, complex_out=True)
    total = torch.zeros_like(h)
    w = 2 * PI * freqs[None, :]
    for r, node in enumerate(direct.rad_nodes):
        topo = Topology.from_dump(d, inject=node)
        topo.wall_rad = torch.zeros_like(topo.wall_rad)
        p = transfer_function(topo, *args, return_nodes=True)  # [B, F, N]
        a = el["rad_area"][:, r][:, None]
        lr = (8.0 * RHO) / (3.0 * PI * torch.sqrt(PI * a))
        rr = (128.0 * RHO * C_SOUND) / (9.0 * PI * PI * a)
        y_rad = 1.0 / rr + 1.0 / (1j * w * lr)
        total = total + p[:, :, direct.inject] * y_rad
    sealed = h.abs() == 0  # mouth and velum both closed: no sound leaves (both sides must agree)
    assert total[sealed].abs().max() < 1e-12 if sealed.any() else True
    err_db = (20 * torch.log10(total[~sealed].abs() / h[~sealed].abs())).abs().max()
    assert err_db < 1e-6, err_db
    assert (torch.angle(total[~sealed] / h[~sealed])).abs().max() < 1e-6
