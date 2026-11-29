import json
from pathlib import Path

import pytest
import torch

from diff_chimera.model import ChimeraVowel

REF = Path(__file__).parent.parent / "data" / "ref.json"
pytestmark = pytest.mark.skipif(not REF.exists(), reason="run exporter first")
N = 120


@pytest.fixture(scope="module")
def setup():
    return ChimeraVowel(str(REF)), json.load(open(REF))["samples"][:N]


def test_frame_and_tubes_match_rust(setup):
    m, S = setup
    for s in S:
        fr = m.tract.frame(s["artic"])
        g = s["frame"]["grid"]
        assert fr["d"].shape[0] == len(g)
        for key, ref in (("d", "d"), ("area", "area"), ("s", "s")):
            r = torch.tensor([x[ref] for x in g], dtype=torch.float64)
            assert (fr[key] - r).abs().max() < 1e-9, key
        ph, orr, ph_min, or_min, *_ = m.tract.resample(s["artic"], fr, m.meta["n_ph"], m.meta["n_or"])
        for v, r in ((ph, "ph_areas"), (orr, "or_areas"), (ph_min, "ph_min"), (or_min, "or_min")):
            assert (v - torch.tensor(s[r], dtype=torch.float64)).abs().max() < 1e-9


def test_network_inputs_match_rust(setup):
    m, S = setup
    for s in S[:30]:
        area, dx, port = m.network_inputs(s["artic"])
        i = s["inputs"]
        assert torch.allclose(area, torch.tensor(i["area_target"], dtype=torch.float64), atol=1e-10)
        assert torch.allclose(dx, torch.tensor(i["dx_target"], dtype=torch.float64), atol=1e-10)
        assert torch.allclose(port, torch.tensor(i["port_area_target"], dtype=torch.float64), atol=1e-10)


def test_end_to_end_transfer_matches_rust(setup):
    m, S = setup
    mag = m([s["artic"] for s in S])
    ref = torch.tensor([s["mag"] for s in S], dtype=torch.float64)
    assert (20 * (mag / ref).log10()).abs().max() < 1e-6


def test_gradients_reach_articulators(setup):
    m, S = setup
    a = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in S[0]["artic"].items()}
    m([a], hard=False).log().sum().backward()
    for k in ("jaw", "tb_x", "tb_y", "lip_ap", "lip_prot", "larynx", "root"):
        assert a[k].grad is not None and torch.isfinite(a[k].grad), k
    assert sum(abs(a[k].grad) for k in ("jaw", "tb_x", "tb_y", "lip_ap")) > 0
