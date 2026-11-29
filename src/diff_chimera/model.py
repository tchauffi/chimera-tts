"""End-to-end differentiable CHIMERA vowel path: articulators -> areas -> elements -> |H(f)|."""

from __future__ import annotations

import json

import torch

from .elements import Static, linear_elements
from .tract import MALE, Body, Tract
from .transfer import Topology, transfer_function


class ChimeraVowel:
    """Frequency-domain (linearised) airway for a male body. Constants come from the exporter dump."""

    def __init__(self, ref_json: str, body: Body = MALE):
        d = json.load(open(ref_json))
        self.meta = d["meta"]
        self.topo = Topology.from_dump(d)
        self.static = Static.from_dump(d)
        s0 = d["samples"][0]["inputs"]
        self.base_area = torch.tensor(s0["area_target"], dtype=torch.float64)
        self.base_dx = torch.tensor(s0["dx_target"], dtype=torch.float64)
        self.base_port = torch.tensor(s0["port_area_target"], dtype=torch.float64)
        self.freqs = torch.tensor(d["freqs"], dtype=torch.float64)
        self.tract = Tract(body)

    def network_inputs(self, artic: dict):
        """(area[N], dx[N], port_area[NB]) of the network for one articulation (target geometry)."""
        m = self.meta
        fr = self.tract.frame(artic)
        ph, orr, ph_min, or_min, ph_len, or_len = self.tract.resample(artic, fr, m["n_ph"], m["n_or"])
        n_ph, n_or = m["n_ph"], m["n_or"]
        ph_sim = torch.clamp(ph_len, min=n_ph * m["dx_stable"])
        or_sim = torch.clamp(or_len, min=n_or * m["dx_stable"])
        area, dx, port = self.base_area.clone(), self.base_dx.clone(), self.base_port.clone()
        p0, o0 = m["ph_first"], m["or_first"]
        area = torch.cat([area[:p0], ph.clamp_min(0.0), area[p0 + n_ph:o0], orr.clamp_min(0.0), area[o0 + n_or:]])
        dx = torch.cat([dx[:p0], (ph_sim / n_ph).expand(n_ph), dx[p0 + n_ph:o0], (or_sim / n_or).expand(n_or), dx[o0 + n_or:]])
        port = torch.cat([port[:m["velum_port"]], fr["velum_port"][None], port[m["velum_port"] + 1:]])
        return area, dx, port

    def __call__(self, artics: list[dict], hard: bool = True, sharp: float = 4.0, freqs=None, return_areas: bool = False):
        """|H| [B, F] for a list of articulation dicts (at `freqs`, default the dump's grid).

        With `return_areas`, also returns the tube areas [B, n_ph + n_or] (pharynx then oral).
        """
        ins = [self.network_inputs(a) for a in artics]
        area, dx, port = (torch.stack(x) for x in zip(*ins))
        el = linear_elements(self.static, area, dx, port, hard=hard, sharp=sharp)
        fq = self.freqs if freqs is None else freqs
        mag = transfer_function(self.topo, el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], fq)
        if return_areas:
            m = self.meta
            tubes = torch.cat([area[:, m["ph_first"]: m["ph_first"] + m["n_ph"]], area[:, m["or_first"]: m["or_first"] + m["n_or"]]], 1)
            return mag, tubes
        return mag
