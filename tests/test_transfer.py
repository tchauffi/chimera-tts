import json
from pathlib import Path

import pytest
import torch

from diff_chimera.transfer import Topology, transfer_function

REF = Path(__file__).parent.parent / "data" / "ref.json"
pytestmark = pytest.mark.skipif(not REF.exists(), reason="run exporter first: see README")


def _load():
    d = json.load(open(REF))
    f = lambda k: torch.tensor([s["el"][k] for s in d["samples"]], dtype=torch.float64)
    gate = torch.tensor([[float(x) for x in s["el"]["open"]] for s in d["samples"]], dtype=torch.float64)
    freqs = torch.tensor(d["freqs"], dtype=torch.float64)
    return d, Topology.from_dump(d), f, gate, freqs


def test_matches_rust():
    d, topo, f, gate, freqs = _load()
    mag = transfer_function(topo, f("l"), f("r"), gate, f("c"), f("wall_area"), f("rad_area"), freqs)
    ref = torch.tensor([s["mag"] for s in d["samples"]], dtype=torch.float64)
    assert (20 * (mag / ref).log10().abs()).max() < 1e-6


def test_gradients_finite():
    d, topo, f, gate, freqs = _load()
    l, c, wa, ra = (f("l").requires_grad_(), f("c").requires_grad_(),
                    f("wall_area").requires_grad_(), f("rad_area").requires_grad_())
    mag = transfer_function(topo, l, f("r"), gate, c, wa, ra, freqs)
    mag.log().sum().backward()
    for t in (l, c, wa, ra):
        assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0


def test_elements_match_rust():
    from diff_chimera.elements import Static, linear_elements

    d, topo, f, gate, freqs = _load()
    st = Static.from_dump(d)
    g = lambda k: torch.tensor([s["inputs"][k] for s in d["samples"]], dtype=torch.float64)
    el = linear_elements(st, g("area_target"), g("dx_target"), g("port_area_target"), hard=True)
    op = gate.bool()
    for k in ("l", "r"):
        ref = f(k)
        assert torch.allclose(el[k][op], ref[op], rtol=1e-12), k
    for k in ("c", "wall_area", "rad_area"):
        assert torch.allclose(el[k], f(k), rtol=1e-12), k
    assert (el["gate"] == gate).all()
    mag = transfer_function(topo, el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], freqs)
    ref = torch.tensor([s["mag"] for s in d["samples"]], dtype=torch.float64)
    assert (20 * (mag / ref).log10().abs()).max() < 1e-6


def test_soft_elements_differentiable():
    from diff_chimera.elements import Static, linear_elements

    d, topo, f, gate, freqs = _load()
    st = Static.from_dump(d)
    g = lambda k: torch.tensor([s["inputs"][k] for s in d["samples"]], dtype=torch.float64)
    area = g("area_target").requires_grad_()
    el = linear_elements(st, area, g("dx_target"), g("port_area_target"), hard=False)
    mag = transfer_function(topo, el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], freqs)
    mag.log().sum().backward()
    assert torch.isfinite(area.grad).all() and area.grad.abs().sum() > 0
