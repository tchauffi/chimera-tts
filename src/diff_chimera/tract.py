"""Differentiable port of CHIMERA's `HumanVocalTract::compute` and `resample` (anatomy/human.rs).

One articulation per call (the polylines have posture-dependent lengths, so frames are not
batched); everything inside is vectorised torch, so gradients flow from areas back to the
articulators. Python control flow only branches on values (as the Rust does), never on the
autograd graph, so each call differentiates the branch it took.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .geom import (
    DEG, PI, T, arc, bezier2, bezier3, catmull_rom, clamp, crossings, hyp, lerp, norm2,
    point_along, polar, project_on, pt, rotate_about, signed_gap, smoothstep, tangent_angle_upper,
)

ARC_POINTS = 32
LAB_HANDOVER, LAB_GAP, LAB_FRONT_OPENS, LAB_FRONT_RAMP = 0.5, 0.3, 0.7, 0.1

NEUTRAL = dict(
    jaw=0.6, tb_x=2.9, tb_y=6.85, tt_x=6.45, tt_y=7.3, tt_curl=0.0, root=0.0, lip_ap=0.7,
    lip_prot=0.2, lip_width=0.5, labiodental=0.0, velum=-0.15, larynx=0.0, epilarynx=0.0,
    ventricular=0.0, lateral=0.0, dorsum=0.0,
)


@dataclass
class Body:
    scale: float = 1.0
    pharynx: float = 1.0
    tongue_radius: float = 2.25
    lip_width: float = 4.6


MALE = Body()


class Tract:
    def __init__(self, body: Body = MALE):
        self.body = body
        self.k = body.scale
        p = self.p
        self.phar_wall = catmull_rom(torch.stack([p(-1.0, -1.5), p(-1.1, 1.5), p(-1.2, 3.6), p(-1.3, 5.6), p(-1.38, 7.5), p(-1.33, 8.9), p(-1.05, 10.1), p(-0.45, 10.9), p(0.4, 11.3)]), 4)
        self.pns = p(1.0, 9.75)
        self.palate = catmull_rom(torch.stack([p(1.0, 9.6), p(1.8, 9.92), p(2.7, 10.18), p(3.6, 10.3), p(4.4, 10.25), p(5.1, 10.05), p(5.7, 9.72), p(6.15, 9.36), p(6.5, 9.05), p(6.78, 8.7), p(6.98, 8.3), p(7.12, 7.95)]), 3)
        self.condyle = p(-2.5, 10.5)
        self.polar_c = p(2.6, 6.95)
        self.polar_c2 = p(5.0, 6.85)
        self.area_law = dict(pharynx=(2.0, 1.4), oral=(2.6, 1.4), front=(2.0, 1.4), ahead=(1.6, 1.4))

    # template -> body coordinates
    def p(self, x, y):
        k, ph = self.k, self.body.pharynx
        x, y = T(x), T(y)
        xx = torch.where(x > 0.5, 0.5 + (x - 0.5) * 0.86, x)
        yy = torch.where(y < 7.0, 7.0 - (7.0 - y) * ph, y)
        return torch.stack([xx * k, yy * k], dim=-1)

    # ------------------------------------------------------------------ outlines
    def outlines(self, a: dict):
        k, body = self.k, self.body
        a = {key: T(a[key]) for key in a}
        P = self.p
        lar = a["larynx"] * k
        glottis = P(0.0, 0.0) + torch.stack([T(0.0), lar])
        jaw_ref = P(6.95, 7.75)
        jaw_r = hyp(*(self.condyle - jaw_ref))
        phi = -clamp(a["jaw"], -0.2, 3.0) * k / jaw_r
        J = lambda x, y: rotate_about(P(x, y), self.condyle, phi)

        # velum
        v_open = clamp(a["velum"] / 1.2, 0.0, 1.0)
        v_ang = (194.0 + 46.0 * v_open) * DEG
        v_len = 2.8 * k
        s = torch.arange(11, dtype=torch.float64) / 10.0
        sag = torch.sin(s * PI) * k * (0.3 * v_open - 0.12)
        c = self.pns + v_len * s[:, None] * torch.stack([torch.cos(v_ang), torch.sin(v_ang)]) + torch.stack([torch.zeros_like(sag), -sag], -1)
        nrm = torch.stack([-torch.sin(v_ang), torch.cos(v_ang)])
        th = ((0.48 - 0.2 * s) * k)[:, None]
        vel_oral = c + nrm * th
        vel_nasal = c - nrm * th
        pal0 = self.palate[0]
        u = s / 0.35
        w = torch.where(u < 1.0, (1.0 - u) ** 2, torch.zeros_like(u))[:, None]
        vel_oral = vel_oral + (pal0 - vel_oral) * w

        # outer contour
        outer = []
        uv_y = vel_oral[-1, 1] - 0.3 * k
        for i in range(self.phar_wall.shape[0]):
            q = self.phar_wall[i]
            if q[1] < uv_y:
                outer.append(q[None])
                continue
            if i > 0:
                aa = self.phar_wall[i - 1]
                outer.append((aa + (q - aa) * clamp((uv_y - aa[1]) / torch.clamp(q[1] - aa[1], min=1e-9), 0.0, 1.0))[None])
            break
        roof_start = sum(o.shape[0] for o in outer)
        outer.append(vel_oral.flip(0))
        outer.append(self.palate[1:])
        roof_end = sum(o.shape[0] for o in outer) - 1

        prot = clamp(a["lip_prot"], -0.2, 1.6) * k
        spread_w = clamp(a["lip_width"], 0.0, 1.0)
        y_mid = (7.85 - 0.3 * a["jaw"]) * k
        lab = clamp(a["labiodental"], 0.0, 1.0)
        ap = a["lip_ap"] * k
        lip_front_x = P(8.15 + 0.12 * (1.0 - spread_w), 0.0)[..., 0] + prot * 0.95
        ul_edge = torch.stack([lip_front_x - 0.15 * k, y_mid + ap * 0.35 + lab * 0.35 * k])
        ll_edge = torch.stack([lip_front_x - 0.25 * k, y_mid - ap * 0.65])
        if lab.item() > 0.0:
            incisor = self.palate[-1]
            target = torch.stack([incisor[0] + 0.05 * k, incisor[1] - torch.clamp(a["lip_ap"] * k, min=-0.1)])
            ll_edge = lerp(ll_edge, target, lab)
            ul_edge = lerp(ul_edge, torch.stack([incisor[0] + 0.55 * k, incisor[1] + 0.45 * k]), lab * 0.7)
        ul_base = P(7.32, 8.35)
        upper_lip_in = bezier3(ul_base, ul_base + torch.stack([0.3 * k + prot * 0.4, T(0.05 * k)]), ul_edge + pt(-0.35 * k, 0.12 * k), ul_edge, 7)
        outer.append(upper_lip_in)
        outer = torch.cat(outer, 0)

        # tongue
        r = T(body.tongue_radius * k)
        b = P(a["tb_x"], a["tb_y"])
        b0 = P(NEUTRAL["tb_x"], NEUTRAL["tb_y"])
        vallecula = P(0.75, 3.3) + torch.stack([0.45 * (b[0] - b0[0]) + a["root"] * k, 0.3 * (b[1] - b0[1]) + 0.55 * lar])
        epi_base = P(0.3, 2.4) + torch.stack([T(0.0), lar])
        epi_tip = P(0.0, 4.5) + torch.stack([0.35 * (vallecula[0] - 0.75 * k), lar * 0.8 + 0.15 * (b[1] - b0[1])])
        th_b = T(200.0 * DEG)
        p_b = polar(b, r, th_b)
        tan_b = torch.stack([torch.sin(th_b), -torch.cos(th_b)])
        h_r = hyp(*(vallecula - p_b)) / 3.0
        root = bezier3(vallecula, vallecula + torch.stack([T(0.08 * k), h_r]), p_b - tan_b * h_r, p_b, 9)
        tip = P(a["tt_x"], a["tt_y"])
        d_t = hyp(*(tip - b))
        if d_t.item() < r.item() * 1.05:
            tip = b + norm2(tip - b) * r * 1.05
        th_f = tangent_angle_upper(b, r, tip)
        if th_f is None:
            th_f = torch.atan2(tip[1] - b[1], tip[0] - b[0])
        while th_f.item() > th_b.item():
            th_f = th_f - 2.0 * PI
        while th_f.item() < th_b.item() - 2.0 * PI:
            th_f = th_f + 2.0 * PI
        arc_pts = arc(b, r, th_b, th_f, ARC_POINTS)
        p_f = arc_pts[-1]
        tan_f = torch.stack([torch.sin(th_f), -torch.cos(th_f)])
        bl = hyp(*(p_f - tip))
        curl = clamp(a["tt_curl"], 0.0, 1.0)
        ctrl = p_f + tan_f * bl * 0.5 + torch.stack([T(0.0), (0.18 + 0.5 * curl) * k])
        blade = bezier2(p_f, ctrl, tip, 7)
        if a["dorsum"].item() > 0.0:
            x0, x1 = b[0], tip[0]

            def dip(q):
                uu = (q[:, 0] - x0) / torch.clamp(x1 - x0, min=1e-6)
                inr = (uu > 0) & (uu < 1)
                ww = torch.sin(PI * torch.where(inr, uu, torch.full_like(uu, 0.5)) ** 0.8)
                dy = torch.where(inr, -a["dorsum"] * 0.9 * k * ww * ww, torch.zeros_like(uu))
                return q + torch.stack([torch.zeros_like(dy), dy], -1)

            arc_pts = dip(arc_pts)
            blade = torch.cat([blade[:1], dip(blade[1:-1]), blade[-1:]], 0)
        fren = J(5.7, 6.15)
        under = bezier2(tip, tip + torch.stack([-0.3 * k - curl * 0.4 * k, T(-0.6 * k)]), fren, 6)
        floor = torch.stack([fren, J(6.2, 6.25), J(6.45, 6.55)])
        li_tip = J(6.95, 7.75)
        lower_teeth = torch.stack([J(6.45, 6.55), J(6.72, 7.15), li_tip, J(7.12, 7.45)])
        ll_base = J(7.12, 7.45)
        lower_lip_in = bezier3(ll_base, ll_base + torch.stack([0.25 * k + prot * 0.3, T(-0.05 * k)]), ll_edge + pt(-0.3 * k, -0.12 * k), ll_edge, 7)

        # inner contour
        inner = [torch.stack([epi_base, epi_tip])]
        y_root = epi_tip[1] + 0.05 * k
        back = torch.cat([root, arc_pts[1:]], 0)
        root_len = root.shape[0]
        above = (back[:, 1] > y_root).nonzero()
        if above.numel() == 0:
            start = back.shape[0] - 1
        else:
            start = int(above[0])
            if start > 0:
                aa, bb = back[start - 1], back[start]
                inner.append((aa + (bb - aa) * clamp((y_root - aa[1]) / torch.clamp(bb[1] - aa[1], min=1e-9), 0.0, 1.0))[None])
        if start < root_len:
            inner.append(root[start:])
            inner.append(arc_pts[1:])
        else:
            inner.append(arc_pts[start - root_len + 1:][1:])
        inner += [blade[1:], under[1:], floor[1:], lower_teeth[1:], lower_lip_in]
        inner = torch.cat(inner, 0)

        return dict(
            outer=outer, inner=inner, roof_start=roof_start, roof_end=roof_end, tip=tip, b=b,
            ul_edge=ul_edge, ll_edge=ll_edge, lab=lab, ap=ap, spread_w=spread_w, glottis=glottis,
            root=root, arc_pts=arc_pts, blade=blade, under=under, floor=floor, lar=lar,
            lower_teeth=lower_teeth, upper_lip=upper_lip_in, lower_lip=lower_lip_in, tongue_r=r,
            vel_oral=vel_oral, jaw_pivot=self.condyle, jaw_phi=phi,
        )

    # ------------------------------------------------------------------ grid
    def _measure(self, o, dirv, max_len, outer, inner, fan):
        k = self.k
        t, valid, _ = crossings(o, dirv, outer, 0.0, max_len)
        if not valid.any():
            return None
        t_out = t[valid].min()
        if fan:
            t_in = self._fan_inner(o, dirv, t_out, inner)
        else:
            t2, v2, _ = crossings(o, dirv, inner, 0.0, t_out.item() + 1.5 * k)
            m = v2 & (t2 < t_out + 1.5 * k)
            t_in = t2[m].max() if m.any() else torch.clamp(t_out - 3.5 * k, min=0.0)
        d = torch.clamp(t_out - t_in, min=0.0)
        p_in = o + dirv * torch.minimum(t_in, t_out)
        p_out = o + dirv * t_out
        return dict(inner=p_in, outer=p_out, d=d)

    def _fan_inner(self, o, dirv, t_out, inner):
        k = self.k
        t, valid, ex = crossings(o, dirv, inner, 0.0, t_out.item() + 1.5 * k)
        tv, ev = t[valid], ex[valid]
        order = torch.argsort(tv.detach(), stable=True)
        tv, ev = tv[order], ev[order]
        n = tv.shape[0]
        i = 0
        if n > 0 and bool(ev[0]):
            t_in = tv[0]
            i = 1
        else:
            tb, vb, _ = crossings(o, -dirv, inner, 0.0, 2.5 * k)
            tb_min = tb[vb].min() if vb.any() else T(2.5 * k)
            t_in = -torch.minimum(tb_min, T(2.5 * k))
        tissue = T(0.0)
        while i < n and tv[i].item() < t_out.item():
            if bool(ev[i]):
                i += 1
                continue
            bb = tv[i + 1] if i + 1 < n else t_out + 1.5 * k
            tissue = tissue + torch.minimum(bb, t_out) - tv[i]
            i += 2
        return t_in + tissue

    def grid(self, a: dict, ol: dict):
        k, body = self.k, self.body
        a = {key: T(a[key]) for key in a}
        outer, inner = ol["outer"], ol["inner"]
        glottis, tip, ul_edge, ll_edge, lab = ol["glottis"], ol["tip"], ol["ul_edge"], ol["ll_edge"], ol["lab"]
        y_epi_top = glottis[1] + 2.4 * k * body.pharynx
        y_phar_top = self.polar_c[1]
        n_ph = 12
        rows = []  # (inner, outer, d, region)
        split_index = -1

        def add(m, region):
            rows.append((m["inner"], m["outer"], m["d"], region))

        for i in range(n_ph):
            y = lerp(y_epi_top + 0.12 * k, y_phar_top, i / n_ph)
            m = self._measure(torch.stack([T(4.6 * k), y]), pt(-1.0, 0.0), 9.0 * k, outer, inner, False)
            if m is not None:
                add(m, 1)
        n_rad = 30
        for i in range(n_rad + 1):
            t = i / n_rad
            ang = (180.0 + (36.0 - 180.0) * t) * DEG
            w = 0.0 if t < 0.45 else (t - 0.45) / 0.55
            c = lerp(self.polar_c, self.polar_c2, w * w * (3.0 - 2.0 * w))
            dirv = pt(torch.cos(T(ang)), torch.sin(T(ang)))
            m = self._measure(c, dirv, 8.0 * k, outer, inner, True)
            if m is None:
                continue
            if split_index < 0 and ang <= 150.0 * DEG:
                split_index = len(rows)
            add(m, 1 if split_index < 0 else 2)
        incisor_tip = self.palate[-1]
        x_start = incisor_tip[0] + 0.03 * k
        x_end = torch.maximum(x_start + 0.3 * k, torch.minimum(ul_edge[0], ll_edge[0]) - 0.04 * k)
        n_fr = 6
        teeth_idx = len(rows)
        for i in range(n_fr):
            x = lerp(x_start, x_end, i / (n_fr - 1.0))
            m = self._measure(torch.stack([x, T(4.0 * k)]), pt(0.0, 1.0), 8.0 * k, outer, inner, False)
            if m is None:
                continue
            if x.item() > ll_edge[0].item():
                face = torch.minimum(ll_edge[1] - (x - ll_edge[0]) * 4.0 / 3.0, m["outer"][1])
                opn = smoothstep(LAB_FRONT_OPENS, 1.0, lab) * smoothstep(0.0, LAB_FRONT_RAMP * k, x - ll_edge[0])
                y_in = lerp(face, m["outer"][1] - 3.5 * k, opn)
                m = dict(inner=torch.stack([x, y_in]), outer=m["outer"], d=m["outer"][1] - y_in)
            add(m, 3)
        g_in = torch.stack([r[0] for r in rows])
        g_out = torch.stack([r[1] for r in rows])
        d = torch.stack([r[2] for r in rows])
        region = torch.tensor([r[3] for r in rows])
        return dict(inner=g_in, outer=g_out, mid=(g_in + g_out) * 0.5, d=d, region=region, split_index=split_index, teeth_idx=teeth_idx, n_ph=n_ph)

    # ------------------------------------------------------------------ frame
    def frame(self, a: dict) -> dict:
        k, body = self.k, self.body
        a = {key: T(a[key]) for key in a}
        ol = self.outlines(a)
        g = self.grid(a, ol)
        tip, lab, ap = ol["tip"], ol["lab"], ol["ap"]
        ul_edge, ll_edge, spread_w = ol["ul_edge"], ol["ll_edge"], ol["spread_w"]
        outer = ol["outer"]
        d = g["d"]
        lip_w = (1.1 + (body.lip_width - 1.1) * spread_w) * k

        # contact model
        roof = outer[ol["roof_start"]: ol["roof_end"] + 1]
        seg = hyp(*(roof[1:] - roof[:-1]).unbind(-1))
        cum = torch.cat([torch.zeros(1, dtype=torch.float64), seg.cumsum(0)])
        tip_pts = torch.cat([ol["blade"][2:], ol["under"][1:3]], 0)
        tip_c = project_on(roof, cum, tip_pts)["signed"].min()
        body_c = project_on(roof, cum, ol["arc_pts"])["signed"].min()
        outl = torch.cat([ol["root"], ol["arc_pts"][1:], ol["blade"][1:], ol["under"][1:], ol["floor"][1:], ol["root"][:1]], 0)
        press = 1.0 - smoothstep(-0.06 * k, 0.0, torch.minimum(tip_c, body_c))
        half = 0.1 * k * (1.0 + press)
        roof_len = cum[-1]
        pr = project_on(roof, cum, g["outer"])
        on_roof = 1.0 - smoothstep(0.15 * k, 0.25 * k, pr["dist"])
        dc = signed_gap(outl, g["outer"])
        probe = torch.stack([signed_gap(outl, point_along(roof, cum, (pr["s"] + fr * half).clamp(0.0, roof_len.item()))) for fr in (-1.0, -0.5, 0.5, 1.0)], 0)
        dc_n = torch.minimum(dc, probe.min(0).values)
        dc = torch.where(dc - half - pr["dist"] <= 0.6 * k, dc_n, dc)
        w = (1.0 - smoothstep(0.15 * k, 0.6 * k, dc)) * on_roof
        cap = (1.0 - smoothstep(0.45 * k, 0.6 * k, dc)) * on_roof
        dp = torch.clamp(dc, min=0.0)
        dm = d + (torch.minimum(d, dp) - d) * cap
        d = torch.where(on_roof > 0, dm + (dp - dm) * w, d)

        # lip contact
        edge_x = torch.minimum(ul_edge[0], ll_edge[0])
        rl = 0.6 * k
        lab_open = smoothstep(0.0, LAB_HANDOVER, lab)
        px = self.palate[-1][0]
        if lab_open.item() >= 1.0:
            ap_eff = T(float("inf"))
        else:
            ap_eff = ap + LAB_GAP * k * lab_open / (1.0 - lab_open)
        mid = g["mid"]
        dxl = torch.clamp(edge_x - mid[:, 0], min=0.0)
        lipd = torch.clamp(ap_eff + dxl * dxl / (2.0 * rl), min=0.0)
        apply = (g["region"] == 3) & (mid[:, 0] >= px)
        d = torch.where(apply, torch.minimum(d, lipd), d)

        # area laws
        a_p, b_p = self.area_law["pharynx"]
        a_o, b_o = self.area_law["oral"]
        a_f, b_f = self.area_law["front"]
        a_h, b_h = self.area_law["ahead"]
        teeth_x = px
        dd = torch.clamp(d, min=0.0)
        ahead = smoothstep(0.0, 0.4 * k, mid[:, 0] - tip[0])
        area_ph = a_p * dd**b_p
        area_or = lerp(a_o * dd**b_o, a_h * dd**b_h, ahead)
        u = clamp((mid[:, 0] - teeth_x) / (0.45 * k), 0.0, 1.0)
        area_fr = lerp(a_f * dd**b_f, (PI / 4.0) * dd * lip_w, u)
        reg = g["region"]
        area = torch.where(reg == 1, area_ph, torch.where(reg == 2, area_or, area_fr))
        # spike suppression (sequential, uses already-clamped left neighbour)
        al = list(area.unbind(0))
        for i in range(1, len(al) - 1):
            lim = 1.35 * torch.maximum(al[i - 1], al[i + 1])
            al[i] = torch.minimum(al[i], lim)
        area = torch.stack(al)
        if a["lateral"].item() > 0.0:
            near = (reg >= 2) & (hyp(mid[:, 0] - tip[0], mid[:, 1] - tip[1]) < 1.4 * k)
            area = torch.where(near, torch.maximum(area, a["lateral"] * 0.35 * k * k), area)

        # centreline s
        epi_len = 2.4 * k * body.pharynx
        steps = hyp(*(mid[1:] - mid[:-1]).unbind(-1))
        s = epi_len + torch.cat([torch.zeros(1, dtype=torch.float64), steps.cumsum(0)])
        split = g["split_index"]
        n_ph = g["n_ph"]
        teeth_s = s[g["teeth_idx"]] if g["teeth_idx"] < s.shape[0] else s[-1]
        pharynx_length = s[split] if split > 0 else s[n_ph]
        return dict(
            d=d, area=area, s=s, mid=mid, region=reg, split_index=split, teeth_s=teeth_s,
            lip_s=s[-1], pharynx_length=pharynx_length, length=s[-1], lip_area=area[-1],
            velum_port=torch.clamp(a["velum"], min=0.0) * k * k, **{kk: ol[kk] for kk in ("outer", "inner", "tip")},
            ray_inner=g["inner"], ray_outer=g["outer"], glottis=ol["glottis"],
            **{kk: ol[kk] for kk in ("b", "ul_edge", "ll_edge", "lower_teeth", "upper_lip", "lower_lip", "tongue_r", "vel_oral", "blade", "under", "floor")},
            palate=self.palate, jaw_pivot=ol["jaw_pivot"], jaw_phi=ol["jaw_phi"],
        )

    # ------------------------------------------------------------------ epilarynx + resample
    def epilarynx_area(self, a: dict, s, epi_len):
        k = self.k
        u = s / epi_len
        vent = 0.95 * (1.0 - 0.75 * clamp(a["ventricular"], 0.0, 1.0))
        top = lerp(1.9, 0.35, clamp(a["epilarynx"], 0.0, 1.0))

        def f(x):
            hi = torch.minimum(lerp(1.2, top, (x - 0.5) / 0.5), top)
            return torch.where(x < 0.3, torch.full_like(x, 1.3), torch.where(x < 0.5, vent.expand_as(x), hi))

        r = 0.03
        area = f(u)
        for u0 in (0.3, 0.5):
            ramp = lerp(f(T(u0 - r) + 0 * u), f(T(u0 + r) + 0 * u), (u - (u0 - r)) / (2.0 * r))
            area = torch.where((u - u0).abs() < r, ramp, area)
        return area * k * k

    def resample(self, a: dict, fr: dict, n_ph: int, n_or: int):
        """Two uniform tubes (pharynx, oral) of harmonic-mean areas. Returns (ph, or, ph_min, or_min, ph_len, or_len)."""
        a = {key: T(a[key]) for key in a}
        k = self.k
        epi_len = T(2.4 * k * self.body.pharynx)
        flare = 0.1 * epi_len
        gs, ga = fr["s"], fr["area"]

        def area_at(s):
            epi = self.epilarynx_area(a, s, epi_len)
            lo = (torch.searchsorted(gs.detach(), s.detach().contiguous(), right=True) - 1).clamp(0, gs.shape[0] - 2)
            t = (s - gs[lo]) / torch.clamp(gs[lo + 1] - gs[lo], min=1e-9)
            interp = ga[lo] + (ga[lo + 1] - ga[lo]) * t
            interp = torch.where(s <= gs[0], ga[0].expand_as(s), torch.where(s >= gs[-1], ga[-1].expand_as(s), interp))
            ramp = epi + (ga[0] - epi) * ((s - (epi_len - flare)) / flare)
            return torch.where(s <= epi_len - flare, epi, torch.where(s <= epi_len, ramp, interp))

        def fill(s0, s1, n):
            dd = (s1 - s0) / n
            sub = 8
            i = torch.arange(n, dtype=torch.float64)[:, None]
            j = torch.arange(sub, dtype=torch.float64)[None, :]
            ar = area_at(s0 + dd * (i + (j + 0.5) / sub))  # [n, sub]
            closed = (ar <= 1e-5).any(1)
            safe = torch.where(ar <= 1e-5, torch.ones_like(ar), ar)
            out = sub / (1.0 / safe).sum(1)
            mn = ar.min(1).values
            a0 = s0 + dd * i[:, 0]
            a1 = s0 + dd * (i[:, 0] + 1.0) + torch.where(i[:, 0] == n - 1, 1e-6, 0.0)
            ins = (gs[None, :] >= a0[:, None]) & (gs[None, :] <= a1[:, None])
            gmin = torch.where(ins, ga[None, :].expand(n, -1), torch.full((n, ga.shape[0]), float("inf"), dtype=torch.float64)).min(1).values
            mn = torch.minimum(mn, gmin)
            closed = closed | (ins & (ga[None, :] <= 1e-5)).any(1)
            zero = torch.zeros_like(out)
            return torch.where(closed, zero, out), torch.where(closed, zero, torch.minimum(mn, out))

        sp = fr["pharynx_length"]
        ph, ph_min = fill(T(0.0), sp, n_ph)
        orr, or_min = fill(sp, fr["lip_s"], n_or)
        return ph, orr, ph_min, or_min, sp, fr["lip_s"] - sp
