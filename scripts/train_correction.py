"""Train the neural envelope correction on FDTD harmonic data.

usage: python scripts/train_correction.py [epochs] [hidden]
Needs data/train.npz and data/heldout.npz (scripts/gen_train.py). Writes data/correction.pt.
"""
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from diff_chimera.correction import Correction, profiled_residual, rmse
from diff_chimera.elements import linear_elements
from diff_chimera.fitting import to_artic
from diff_chimera.model import ChimeraVowel
from diff_chimera.transfer import transfer_function

HMAX = 40
F_MAX = 3500.0
_M = None


def _init():
    global _M
    torch.set_num_threads(1)
    _M = ChimeraVowel("data/ref.json")


def _geom(u):
    with torch.no_grad():
        a, dx, p = _M.network_inputs(to_artic(torch.tensor(u)))
    return a.numpy(), dx.numpy(), p.numpy()


def load(name, m):
    path = f"data/base_{name}.npz"
    d = np.load(f"data/{name}.npz")
    u, f0, db = d["u"], d["f0"], d["db"]
    n = np.floor(F_MAX / f0).astype(int)
    h = np.arange(1, HMAX + 1)[None, :]
    mask = (h <= n[:, None]) & ~np.isnan(db) & (np.nan_to_num(db, nan=-999) > -150)
    fq = np.where(mask, h * f0[:, None], 100.0)
    if os.path.exists(path):
        g = np.load(path)
        area, dx, port = g["area"], g["dx"], g["port"]
    else:
        t0 = time.time()
        with ProcessPoolExecutor(14, initializer=_init) as ex:
            res = list(ex.map(_geom, [row for row in u], chunksize=32))
        area, dx, port = (np.stack(x) for x in zip(*res))
        np.savez(path, area=area, dx=dx, port=port)
        print(f"  geometry for {len(u)} postures in {time.time() - t0:.0f}s")
    T = lambda x: torch.tensor(x, dtype=torch.float64)
    base = []
    for i in range(0, len(u), 256):
        sl = slice(i, i + 256)
        el = linear_elements(m.static, T(area[sl]), T(dx[sl]), T(port[sl]), hard=True)
        with torch.no_grad():
            mag = transfer_function(m.topo, el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], T(fq[sl]))
        base.append(20 * torch.log10(mag * 2 * math.pi * T(fq[sl])))
    base = torch.cat(base)
    D = dict(u=T(u), f0=T(f0), fq=T(fq), mask=T(mask.astype(float)), db=T(np.nan_to_num(db, nan=0.0)), base=base)
    keep = D["mask"].sum(1) >= 8  # need enough harmonics for the affine source fit
    print(f"  {name}: kept {int(keep.sum())}/{len(keep)} (>= 8 harmonics)")
    return {k: v[keep] for k, v in D.items()}


def evaluate(net, D, bands=True):
    with torch.no_grad():
        corr = net(D["u"], D["f0"], D["fq"], D["base"], D["mask"]) if net is not None else 0.0
        res = profiled_residual(D["db"], D["base"] + corr, D["fq"], D["f0"], D["mask"])
    out = {"all": rmse(res, D["mask"]).item()}
    if bands:
        for lo, hi in ((0, 1000), (1000, 2000), (2000, 3600)):
            mk = D["mask"] * ((D["fq"] >= lo) & (D["fq"] < hi))
            out[f"{lo}-{hi}Hz"] = rmse(res * mk, mk).item()
    return out


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    hidden = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    torch.manual_seed(0)
    m = ChimeraVowel("data/ref.json")
    print("preparing data...")
    TR, HO = load("train", m), load("heldout", m)
    n = TR["u"].shape[0]
    perm = torch.randperm(n)
    va_idx, tr_idx = perm[: n // 10], perm[n // 10:]
    sub = lambda D, idx: {k: v[idx] for k, v in D.items()}
    TRn, VA = sub(TR, tr_idx), sub(TR, va_idx)
    print(f"train {len(tr_idx)}  val {len(va_idx)}  heldout {HO['u'].shape[0]}")
    print("baseline (linear model, profiled gain+tilt):")
    for name, D in (("val", VA), ("heldout", HO)):
        print(f"  {name}:", {k: round(v, 2) for k, v in evaluate(None, D).items()})

    net = Correction(hidden=hidden, n_art=TR["u"].shape[1]).double()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, bs = 1e9, None, 128
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        p = torch.randperm(len(tr_idx))
        for i in range(0, len(p), bs):
            b = sub(TRn, p[i: i + bs])
            corr = net(b["u"], b["f0"], b["fq"], b["base"], b["mask"])
            res = profiled_residual(b["db"], b["base"] + corr, b["fq"], b["f0"], b["mask"])
            loss = (res**2).sum() / b["mask"].sum()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        net.eval()
        v = evaluate(net, VA, bands=False)["all"]
        if v < best:
            best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
        if ep % 25 == 0 or ep == epochs - 1:
            print(f"  epoch {ep:3d}  train-loss rmse {loss.item() ** 0.5:.2f}  val rmse {v:.2f} dB  ({time.time() - t0:.0f}s)")
    net.load_state_dict(best_state)
    print("corrected:")
    for name, D in (("val", VA), ("heldout", HO)):
        print(f"  {name}:", {k: round(v, 2) for k, v in evaluate(net, D).items()})
    torch.save(dict(state=net.state_dict(), hidden=hidden, n_art=TR["u"].shape[1]), "data/correction.pt")
    print("saved data/correction.pt")


if __name__ == "__main__":
    main()
