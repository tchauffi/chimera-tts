"""Calibrate the differentiable renderer against the FDTD engine (teacher forcing on the engine's own areas and source).

usage: python scripts/calibrate_renderer.py [n_train] [steps] [tag] [full [bodies]]
With "full bodies": the body-conditioned chain (GeomNet v2, data/geomnet_body.pt), from data/renderer_calib_v6.pt, on half
male utterances (data/ds) and half varied-body ones (data/ds_bodies, params "body": {"female", "child"}); held-out
error reported per body group (male / female-like / child-like).
With "full": calibrate the whole differentiable chain from commanded control tracks (ArticDynamics, SourceDynamics,
GeomNet, renderer), starting from data/renderer_calib_v4.pt -- the path the planner drives.
Learns the renderer's calibration parameters (gain, flow law, noise levels and shapes, ...) so that its audio matches
the FDTD audio of the paired dataset (data/ds) under a log-mel + multi-resolution log-STFT loss. Reports held-out
(val split) log-mel distance before/after, broken down by mel band and by frame loudness. Saves data/renderer_calib_<tag>.pt.
"""
import sys
import time

import numpy as np
import torch

from check_renderer import load_utts, tracks
from diff_chimera.geomnet import load_geomnet
from diff_chimera.planner import CONTROL_NAMES
from diff_chimera.renderer import Pipeline, Renderer, load_calibration, mel_fn
from check_renderer import IX

DEV = "cuda"


def crop(t, au, r0, n):
    g = {k: v[r0:r0 + n][None] for k, v in t.items() if k in ("area36", "ph_len", "or_len", "velum", "f0", "effort", "abduction", "closure", "p_lung", "area_min", "x")}
    a = torch.tensor(au[r0 * 240:(r0 + n) * 240], device=DEV)
    return g, a


def stft_mag(x, n_fft):
    w = torch.hann_window(n_fft, device=x.device)
    return torch.log(torch.stft(x, n_fft, n_fft // 4, window=w, return_complex=True).abs() + 1e-5)


def loss_fn(y, ref, mel):
    l = (mel(y) - mel(ref)).abs().mean()
    for n in (512, 2048):
        l = l + 0.5 * (stft_mag(y, n) - stft_mag(ref, n)).abs().mean()
    return l


def render_g(r, g):
    geom = dict(area36=g["area36"], ph_len=g["ph_len"], or_len=g["or_len"], velum=g["velum"], area_min=g.get("area_min"), x=g.get("x"))
    return r.render(geom, {k: g[k] for k in ("f0", "effort", "abduction", "closure", "p_lung")})


FULL = len(sys.argv) > 4 and sys.argv[4] == "full"
BODIES = len(sys.argv) > 5 and sys.argv[5] == "bodies"


def body_of(meta):
    """The utterance's body as the pipeline takes it (None: the male default path)."""
    if not BODIES:
        return None
    from diff_chimera.body import mix
    b = meta["params"].get("body") if isinstance(meta["params"].get("body"), dict) else {}
    return {k: torch.tensor([v], device=DEV) for k, v in mix(b.get("female", 0.0), b.get("child", 0.0)).items()}


def group_of(meta):
    b = meta["params"].get("body") if isinstance(meta["params"].get("body"), dict) else {}
    fe, ch = b.get("female", 0.0), b.get("child", 0.0)
    return "child-like" if ch >= 0.5 else ("female-like" if fe >= 0.5 else "male-like")


def commands(fr, meta, r0=0, n=None):
    n = len(fr) - r0 if n is None else n
    sl = fr[r0:r0 + n]
    V = torch.tensor(sl[:, [IX[f"cmd_{c}"] for c in CONTROL_NAMES]], device=DEV)[None]
    W = torch.tensor(sl[:, [IX[f"w_{c}"] for c in CONTROL_NAMES]], device=DEV)[None]
    return V, W, torch.tensor(sl[:, IX["t"]], device=DEV), torch.tensor([meta["params"].get("f0", 110.0)], device=DEV), body_of(meta)


def evaluate(r, utts, mel):
    errs, band, loud = [], [], []
    groups = {}
    with torch.no_grad():
        for name, fr, au, meta in utts:
            F = len(fr)
            if FULL:  # commands only (the varied-body frames carry no tract-area columns)
                a = torch.tensor(au[: F * 240], device=DEV)
                y = PIPE(*commands(fr, meta))[0][0][: len(a)]
            else:
                g, a = crop(tracks(fr), au, 0, F)
                y = render_g(r, g)[0][: len(a)]
            M, R = mel(y), mel(a)
            d = (M - R).abs()
            errs.append(d.mean().item()); band.append(d.mean(1).cpu().numpy())
            groups.setdefault(group_of(meta), []).append(d.mean().item())
            e = R.mean(0)  # frame loudness (mean log-mel)
            q = torch.quantile(e, torch.tensor([0.33, 0.66], device=DEV))
            loud.append([d[:, e < q[0]].mean().item(), d[:, (e >= q[0]) & (e < q[1])].mean().item(), d[:, e >= q[1]].mean().item()])
    b = np.mean(band, 0)
    if BODIES:
        print("    per body group: " + " | ".join(f"{g} {np.mean(v):.3f} (n={len(v)})" for g, v in sorted(groups.items())), flush=True)
    return np.mean(errs), [b[:20].mean(), b[20:40].mean(), b[40:60].mean(), b[60:].mean()], np.mean(loud, 0)


def report(tag, ev):
    m, b, l = ev
    print(f"  [{tag}] held-out log-mel L1 {m:.3f} | by mel band (low->high quarters) {' '.join(f'{x:.2f}' for x in b)} | by loudness (quiet/mid/loud thirds) {' '.join(f'{x:.2f}' for x in l)}", flush=True)


def main():
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    tag = sys.argv[3] if len(sys.argv) > 3 else "v1"
    if BODIES:
        train = load_utts(n_train // 2, "train") + load_utts(n_train - n_train // 2, "train", "data/ds_bodies")
        val = load_utts(8, "val") + load_utts(24, "val", "data/ds_bodies")
    else:
        train = load_utts(n_train, "train"); val = load_utts(24, "val")
    print(f"{len(train)} train / {len(val)} val utterances", flush=True)
    global PIPE
    mel = mel_fn()
    if FULL:
        r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt" if BODIES else "data/geomnet.pt")),
                             "data/renderer_calib_v6.pt" if BODIES else "data/renderer_calib_v5.pt")
        r.use_corr = True
        for p in r.geomnet.parameters():
            p.requires_grad_(False)
        PIPE = Pipeline(r)
        tr = [(fr, au, meta) for _, fr, au, meta in train]
    else:
        r = Renderer()
        tr = [(tracks(fr), au) for _, fr, au, _ in train]
        # start from the level the sanity check measured
        with torch.no_grad():
            r.log_gain += float(np.log(0.004))
    report("init", evaluate(r, val, mel))
    params = [p for n, p in r.named_parameters() if not n.startswith(("dyn.", "geomnet.", "vowel.")) and p.requires_grad]
    corr = [p for n, p in r.named_parameters() if n.startswith("corr_net.")]
    scal = [p for p in params if all(p is not c for c in corr)]
    opt = torch.optim.Adam([{"params": scal, "lr": 0.01 if FULL else 0.03}, {"params": corr, "lr": 2e-3}])
    rng = np.random.default_rng(0)
    t0 = time.time()
    for step in range(steps):
        batch = [tr[i] for i in rng.choice(len(tr), 4, replace=False)]
        loss = 0.0
        for item in batch:
            if FULL:
                fr, au, meta = item
                F = len(fr); n = min(200, F); r0 = int(rng.integers(0, F - n + 1))
                # the chain's dynamics start at rest: render from the beginning up to the end of the window, score the window
                y = PIPE(*commands(fr, meta, 0, r0 + n))[0][0][r0 * 240:]
                a = torch.tensor(au[r0 * 240:(r0 + n) * 240], device=DEV)
            else:
                t, au = item
                F = len(t["f0"]); n = min(200, F)
                r0 = int(rng.integers(0, F - n + 1))
                g, a = crop(t, au, r0, n)
                y = render_g(r, g)[0]
            y = y[: len(a)]
            loss = loss + loss_fn(y, a, mel) / len(batch)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"  step {step:4d} train loss {loss.item():.3f}  ({time.time() - t0:.0f}s)", flush=True)
    report("calibrated", evaluate(r, val, mel))
    print("  learned:", {n: (round(p.item(), 3) if p.numel() == 1 else [round(x, 2) for x in p.tolist()]) for n, p in r.named_parameters() if not n.startswith(("dyn.", "geomnet.", "vowel.", "corr_net."))})
    torch.save({n: p.detach().cpu() for n, p in r.named_parameters() if not n.startswith(("dyn.", "geomnet.", "vowel."))}, f"data/renderer_calib_{tag}.pt")


if __name__ == "__main__":
    main()
