"""2D geometry helpers (torch, float64). Points are tensors [..., 2]. Port of `anatomy/geom.rs`."""

from __future__ import annotations

import math

import torch

PI = math.pi
DEG = PI / 180.0


def T(x, like: torch.Tensor | None = None) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x
    return torch.tensor(x, dtype=torch.float64, device=None if like is None else like.device)


def pt(x, y) -> torch.Tensor:
    return torch.stack([T(x), T(y)], dim=-1)


def clamp(x, lo, hi):
    x = T(x)
    return torch.minimum(torch.maximum(x, T(lo)), T(hi))


def smoothstep(e0, e1, x):
    t = clamp((T(x) - e0) / (T(e1) - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def hyp(x, y):
    """Smooth hypot (finite gradient at 0)."""
    return torch.sqrt(x * x + y * y + 1e-30)


def norm2(a):
    l = hyp(a[..., 0], a[..., 1])
    return a / l[..., None]


def polar(c, r, ang):
    return torch.stack([c[..., 0] + r * torch.cos(ang), c[..., 1] + r * torch.sin(ang)], dim=-1)


def rotate_about(p, c, ang):
    s, co = torch.sin(ang), torch.cos(ang)
    dx, dy = p[..., 0] - c[..., 0], p[..., 1] - c[..., 1]
    return torch.stack([c[..., 0] + dx * co - dy * s, c[..., 1] + dx * s + dy * co], dim=-1)


def _ts(count: int) -> torch.Tensor:
    return torch.arange(count, dtype=torch.float64) / (count - 1.0)


def bezier3(p0, p1, p2, p3, count: int):
    t = _ts(count)[:, None]
    u = 1.0 - t
    return u**3 * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t**3 * p3


def bezier2(p0, p1, p2, count: int):
    t = _ts(count)[:, None]
    u = 1.0 - t
    return u * u * p0 + 2 * u * t * p1 + t * t * p2


def arc(c, r, a0, a1, count: int):
    ang = a0 + (a1 - a0) * _ts(count)
    return polar(c, r, ang)


def catmull_rom(pts: torch.Tensor, per: int) -> torch.Tensor:
    n = pts.shape[0]
    out = []
    for i in range(n - 1):
        p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, n - 1)]
        t = (torch.arange(per, dtype=torch.float64) / per)[:, None]
        t2, t3 = t * t, t * t * t
        out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-1:])
    return torch.cat(out, 0)


def tangent_angle_upper(c, r, p):
    d = hyp(p[0] - c[0], p[1] - c[1])
    if d.item() <= r.item() * 1.0001:
        return None
    base = torch.atan2(p[1] - c[1], p[0] - c[0])
    return base + torch.acos(r / d)


def crossings(o, d, poly, t_min, t_max):
    """Ray o + t d against polyline [M,2]. Returns (t, valid, exit) over the M-1 segments."""
    A, B = poly[:-1], poly[1:]
    sa = d[0] * (A[:, 1] - o[1]) - d[1] * (A[:, 0] - o[0]) >= 0
    sb = d[0] * (B[:, 1] - o[1]) - d[1] * (B[:, 0] - o[0]) >= 0
    e = B - A
    den = d[0] * e[:, 1] - d[1] * e[:, 0]
    ok = (sa != sb) & (den.abs() >= 1e-15)
    t = ((A[:, 0] - o[0]) * e[:, 1] - (A[:, 1] - o[1]) * e[:, 0]) / torch.where(ok, den, torch.ones_like(den))
    valid = ok & (t >= t_min) & (t <= t_max)
    return t, valid, den < 0


def project_on(poly, cum, pts):
    """Closest point of polyline to each of pts [P,2]. Returns dict of [P] tensors."""
    A, B = poly[:-1], poly[1:]
    e = B - A
    l2 = (e * e).sum(-1)  # [S]
    live = l2 >= 1e-12
    rel = pts[:, None, :] - A[None]  # [P,S,2]
    t = (rel * e[None]).sum(-1) / torch.where(live, l2, torch.ones_like(l2))[None]
    t = t.clamp(0.0, 1.0)
    q = A[None] + e[None] * t[..., None]
    diff = pts[:, None, :] - q
    d = hyp(diff[..., 0], diff[..., 1])
    d = torch.where(live[None], d, torch.full_like(d, float("inf")))
    best, seg = d.min(dim=1)
    idx = torch.arange(pts.shape[0])
    tb = t[idx, seg]
    s = cum[seg] + tb * torch.sqrt(l2[seg])
    cross = e[seg][:, 0] * (pts[:, 1] - A[seg][:, 1]) - e[seg][:, 1] * (pts[:, 0] - A[seg][:, 0])
    sign = torch.where(cross < 0, 1.0, -1.0).to(pts.dtype)
    return dict(s=s, dist=best, signed=sign * best, seg=seg, q=q[idx, seg])


def point_along(poly, cum, s):
    n = cum.shape[0]
    i = (torch.searchsorted(cum.detach(), s.detach().contiguous(), right=False) - 1).clamp(0, n - 2)
    l = cum[i + 1] - cum[i]
    u = torch.where(l > 1e-9, ((s - cum[i]) / torch.where(l > 1e-9, l, torch.ones_like(l))).clamp(0, 1), torch.zeros_like(s))
    return poly[i] + (poly[i + 1] - poly[i]) * u[:, None]


def signed_gap(poly, pts):
    """Distance from pts [P,2] to closed polygon boundary, negative inside (even-odd)."""
    A, B = poly[:-1], poly[1:]
    e = B - A
    l2 = (e * e).sum(-1)
    live = l2 > 1e-12
    rel = pts[:, None, :] - A[None]
    t = torch.where(live[None], (rel * e[None]).sum(-1) / torch.where(live, l2, torch.ones_like(l2))[None], torch.zeros_like(rel[..., 0]))
    t = t.clamp(0.0, 1.0)
    diff = rel - e[None] * t[..., None]
    d2 = (diff * diff).sum(-1)
    best = d2.min(dim=1).values
    px, py = pts[:, None, 0], pts[:, None, 1]
    cond = (A[None, :, 1] > py) != (B[None, :, 1] > py)
    ey = torch.where(cond, e[None, :, 1], torch.ones_like(e[None, :, 1]))
    xint = A[None, :, 0] + (py - A[None, :, 1]) * e[None, :, 0] / ey
    inside = ((cond & (px < xint)).sum(dim=1) % 2) == 1
    d = torch.sqrt(best + 1e-30)
    return torch.where(inside, -d, d)
