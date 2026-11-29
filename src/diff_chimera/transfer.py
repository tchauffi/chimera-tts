"""Differentiable port of CHIMERA's frequency-domain airway transfer function.

Mirrors `crates/chimera/src/airway/frequency.rs::transfer_function`: the linearised
airway network (a tree of lumped nodes) is solved per frequency by leaf-to-root
elimination. Batched over configurations (B) and frequencies (F), complex128.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

RHO = 1.14e-3
C_SOUND = 35000.0
PI = torch.pi


@dataclass
class Topology:
    """Static network structure (shared by all configurations of one body)."""

    n_nodes: int
    a: list[int]
    b: list[int]
    wall_m: torch.Tensor  # [N]
    wall_r: torch.Tensor
    wall_k: torch.Tensor
    wall_rad: torch.Tensor
    fixed: torch.Tensor  # [N] bool
    rad_nodes: list[int]
    inject: int
    cut: list[int]

    def __post_init__(self) -> None:
        # BFS tree from the injection node over all non-cut branches. Whether a branch is
        # actually open is a per-configuration (differentiable) gate applied later.
        n = self.n_nodes
        adj: list[list[int]] = [[] for _ in range(n)]
        for j, (a, b) in enumerate(zip(self.a, self.b)):
            if j in self.cut:
                continue
            adj[a].append(j)
            adj[b].append(j)
        self.order = [self.inject]
        self.parent = [-1] * n
        self.parent_branch = [-1] * n
        seen = {self.inject}
        q = 0
        while q < len(self.order):
            m = self.order[q]
            for j in adj[m]:
                k = self.b[j] if self.a[j] == m else self.a[j]
                if k in seen:
                    continue
                seen.add(k)
                self.parent[k] = m
                self.parent_branch[k] = j
                self.order.append(k)
            q += 1

    @classmethod
    def from_dump(cls, d: dict, dtype=torch.float64, device=None, inject: int | None = None) -> "Topology":
        t = d["topology"]
        f = lambda x: torch.tensor(x, dtype=dtype, device=device)
        return cls(
            n_nodes=t["n_nodes"], a=t["a"], b=t["b"],
            wall_m=f(t["wall_m"]), wall_r=f(t["wall_r"]), wall_k=f(t["wall_k"]),
            wall_rad=f(t["wall_rad"]),
            fixed=torch.tensor(t["fixed"], dtype=torch.bool, device=device),
            rad_nodes=t["rad_nodes"], inject=d["inject"] if inject is None else inject, cut=d["cut"],
        )


def transfer_function(
    topo: Topology,
    l: torch.Tensor,  # [B, NB] branch inertance
    r: torch.Tensor,  # [B, NB] branch resistance
    gate: torch.Tensor,  # [B, NB] branch open gate in [0, 1] (1 = open)
    c: torch.Tensor,  # [B, N] node compliance
    wall_area: torch.Tensor,  # [B, N]
    rad_area: torch.Tensor,  # [B, R] radiator areas
    freqs: torch.Tensor,  # [F] Hz, shared by the batch, or [B, F] per configuration
    complex_out: bool = False,
    return_nodes: bool = False,
    losses: "dict | None" = None,
) -> torch.Tensor:
    """U_rad / U_in for unit volume-velocity injected at `topo.inject`. Returns |.| [B, F], or the complex value (phase included) with `complex_out`.

    With `return_nodes`, returns instead the complex pressure at every node [B, F, N] for that unit injection (zero at
    nodes not reachable from it). Rooted at a radiation node, by reciprocity this is the transfer from a flow source at
    any node to that radiator's pressure (times the radiator's admittance: its radiated flow).

    `losses` (optional, learnable scalars; None = the original lossless-but-viscous network): {"r_scale": broadband factor
    on the branch resistances, "r_sqrt": a resistance growing as sqrt(f / 1 kHz) (viscous and thermal boundary layers;
    widens the upper formants), "wall_scale": factor on the walls' resistance}.
    """
    dev, rdt = l.device, l.dtype
    cdt = torch.complex128 if rdt == torch.float64 else torch.complex64
    B = l.shape[0]
    N = topo.n_nodes
    w = (2 * PI * freqs.clamp_min(1e-3)).to(rdt)
    w = w[None, :, None] if w.dim() == 1 else w[:, :, None]  # [1 or B, F, 1]

    # ---- node shunt admittances Y[k] : [B, F, N]
    gi = w * c[:, None, :]
    gr = torch.zeros_like(gi)
    wm, wr, wk = (topo.wall_m.to(dev), topo.wall_r.to(dev), topo.wall_k.to(dev))
    if losses is not None and "wall_scale" in losses:
        wr = wr * losses["wall_scale"]
    zr = wr[None, None, :]
    zi = w * wm[None, None, :] - wk[None, None, :] / w
    d = zr * zr + zi * zi
    wall_on = (wall_area > 0)[:, None, :]
    d = torch.where(wall_on, d, torch.ones_like(d))  # avoid 0/0 where there is no wall
    wyr = torch.where(wall_on, wall_area[:, None, :] * zr / d, torch.zeros_like(d))
    wyi = torch.where(wall_on, -wall_area[:, None, :] * zi / d, torch.zeros_like(d))
    gr = gr + wyr
    gi = gi + wyi

    rad_yr = torch.zeros(B, 1, N, dtype=rdt, device=dev)
    rad_yi = torch.zeros(B, w.shape[1], N, dtype=rdt, device=dev)
    rad_idx = torch.tensor(topo.rad_nodes, device=dev)
    lr = (8.0 * RHO) / (3.0 * PI * torch.sqrt(PI * rad_area))  # [B, R]
    rr = (128.0 * RHO * C_SOUND) / (9.0 * PI * PI * rad_area)
    rad_yr = rad_yr.index_copy(2, rad_idx, (1.0 / rr)[:, None, :])
    rad_yi = rad_yi.index_copy(2, rad_idx, -1.0 / (w * lr[:, None, :]))
    gr = gr + rad_yr
    gi = gi + rad_yi
    gr = gr + 1e30 * topo.fixed.to(dev).to(rdt)[None, None, :]
    Y = torch.complex(gr, gi)
    wY = torch.complex(wyr, wyi)
    radY = torch.complex(rad_yr.expand_as(rad_yi), rad_yi)

    # ---- per-node series impedance to parent and reachability gate
    if losses is None:
        Z = torch.complex(r, torch.zeros_like(r))[:, None, :] + 1j * w * l[:, None, :]  # [B, F, NB]
    else:
        fk = (w / (2 * PI * 1000.0)).clamp_min(0)                    # f / 1 kHz, [1 or B, F, 1]
        rf = r[:, None, :] * (losses.get("r_scale", 1.0) + losses.get("r_sqrt", 0.0) * torch.sqrt(fk))
        Z = torch.complex(rf, torch.zeros_like(rf)) + 1j * w * l[:, None, :]

    order = topo.order
    y = [Y[:, :, k] for k in range(N)]
    eq: dict[int, torch.Tensor] = {}
    for k in reversed(order[1:]):
        j = topo.parent_branch[k]
        e = y[k] / (1.0 + Z[:, :, j] * y[k])
        e = e * gate[:, j][:, None]
        eq[k] = e
        m = topo.parent[k]
        y[m] = y[m] + e

    p: dict[int, torch.Tensor] = {topo.inject: 1.0 / y[topo.inject]}
    reach: dict[int, torch.Tensor] = {topo.inject: torch.ones(B, 1, dtype=rdt, device=dev)}
    rad_set = set(topo.rad_nodes)
    wall_rad = topo.wall_rad.to(dev)
    u = torch.zeros(B, w.shape[1], dtype=cdt, device=dev)
    for k in order:
        if k != topo.inject:
            m, j = topo.parent[k], topo.parent_branch[k]
            p[k] = p[m] - Z[:, :, j] * (p[m] * eq[k])
            reach[k] = reach[m] * gate[:, j][:, None]
        rk = reach[k]
        if k in rad_set:
            u = u + rk * p[k] * radY[:, :, k]
        if wall_rad[k] > 0:
            u = u + rk * wall_rad[k] * p[k] * wY[:, :, k]
    if return_nodes:
        zero = torch.zeros_like(p[topo.inject])
        # behind a closed branch nothing gets through: mask with the reachability gate, as the radiation sum does
        return torch.stack([p[k] * reach[k] if k in p else zero for k in range(N)], -1)
    return u if complex_out else u.abs()
