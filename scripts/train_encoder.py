"""Train the amortized inversion encoder.

usage: python scripts/train_encoder.py [n_postures] [epochs]
Training data: (a) random postures through the physical model + learned correction (cheap, unlimited),
(b) the real FDTD renders in data/train.npz. Both get random channel EQ and noise on the fly.
Evaluated on the held-out FDTD renders (data/heldout.npz, true articulators known). Writes data/encoder.pt.
"""
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from diff_chimera.correction import load_correction
from diff_chimera.elements import linear_elements
from diff_chimera.fitting import FREE, HI, LO, sample_u, to_artic
from diff_chimera.inversion import HMAX, Encoder, encoder_input, random_eq, wta_loss
from diff_chimera.model import ChimeraVowel
from diff_chimera.transfer import transfer_function

_M = None
RANGE = torch.tensor([HI[k] - LO[k] for k in FREE], dtype=torch.float64)


def _init():
    global _M
    torch.set_num_threads(1)
    _M = ChimeraVowel("data/ref.json")


def _geom(u):
    with torch.no_grad():
        a, dx, p = _M.network_inputs(to_artic(torch.tensor(u)))
    return a.numpy(), dx.numpy(), p.numpy()


def simulate(m, corr, n, seed):
    """n random postures, 2 f0 draws each -> clean harmonic spectra from the physical model + correction."""
    rng = np.random.default_rng(seed)
    u = sample_u(rng, n)
    t0 = time.time()
    with ProcessPoolExecutor(14, initializer=_init) as ex:
        res = list(ex.map(_geom, list(u), chunksize=64))
    area, dx, port = (torch.tensor(np.stack(x)) for x in zip(*res))
    print(f"  geometry for {n} postures: {time.time() - t0:.0f}s", flush=True)
    U, F0, FQ, MK, DB = [], [], [], [], []
    for rep in range(2):
        f0 = torch.tensor(rng.uniform(95, 180, n))
        nh = torch.floor(3500 / f0)
        h = torch.arange(1, HMAX + 1, dtype=torch.float64)[None]
        mask = (h <= nh[:, None]).double()
        fq = torch.where(mask > 0, h * f0[:, None], torch.full_like(mask, 100.0))
        out = []
        for i in range(0, n, 256):
            sl = slice(i, i + 256)
            el = linear_elements(m.static, area[sl], dx[sl], port[sl], hard=True)
            with torch.no_grad():
                mag = transfer_function(m.topo, el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], fq[sl])
                base = 20 * torch.log10(mag * 2 * math.pi * fq[sl])
                uu = torch.tensor(u[sl])
                base = base + corr(uu, f0[sl], fq[sl], base, mask[sl])
            out.append(base)
        U.append(torch.tensor(u)); F0.append(f0); FQ.append(fq); MK.append(mask); DB.append(torch.cat(out))
    return [torch.cat(x) for x in (U, F0, FQ, MK, DB)]


def load_fdtd(name):
    d = np.load(f"data/{name}.npz")
    u, f0, db = torch.tensor(d["u"]), torch.tensor(d["f0"]), d["db"]
    nh = torch.floor(3500 / f0)
    h = torch.arange(1, HMAX + 1, dtype=torch.float64)[None]
    mask = ((h <= nh[:, None]) & torch.tensor(~np.isnan(db)) & torch.tensor(np.nan_to_num(db, nan=-999) > -150)).double()
    fq = torch.where(mask > 0, h * f0[:, None], torch.full_like(mask, 100.0))
    keep = mask.sum(1) >= 8
    return [x[keep] for x in (u, f0, fq, mask, torch.tensor(np.nan_to_num(db, nan=0.0)))]


def augment(db, fq, mask, gen):
    B = db.shape[0]
    sigma = 0.5 + 2.5 * torch.rand(B, 1, dtype=torch.float64, generator=gen)
    noise = torch.randn(B, db.shape[1], dtype=torch.float64, generator=gen) * sigma
    eq = random_eq(B, 3, 3.0, fq, gen) * (torch.rand(B, 1, dtype=torch.float64, generator=gen) < 0.7)
    return (db + noise + eq) * mask


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    m, corr = ChimeraVowel("data/ref.json"), load_correction()
    print("simulating training spectra...", flush=True)
    SIM = simulate(m, corr, n, seed=5)
    FD = load_fdtd("train")
    HO = load_fdtd("heldout")
    TR = [torch.cat([a, b]) for a, b in zip(SIM, FD)]
    print(f"train {TR[0].shape[0]} (sim {SIM[0].shape[0]} + FDTD {FD[0].shape[0]})  heldout FDTD {HO[0].shape[0]}", flush=True)

    net = Encoder().double()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    U, F0, FQ, MK, DB = TR
    N, bs = U.shape[0], 256

    def evaluate():
        u, f0, fq, mk, db = HO
        with torch.no_grad():
            pred = net(encoder_input(db, f0, fq, mk))  # [B,heads,7]
        err_cm = (pred - u[:, None, :]).abs() * RANGE  # [B,heads,7]
        best = err_cm.mean(-1).min(1).values.mean().item()  # oracle head
        head0 = err_cm[:, 0].mean().item()
        avg = ((pred.mean(1) - u).abs() * RANGE).mean().item()
        return best, head0, avg

    t0 = time.time()
    for ep in range(epochs):
        p = torch.randperm(N)
        for i in range(0, N, bs):
            idx = p[i: i + bs]
            db = augment(DB[idx], FQ[idx], MK[idx], gen)
            x = encoder_input(db, F0[idx], FQ[idx], MK[idx])
            loss = wta_loss(net(x), U[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if ep % 10 == 0 or ep == epochs - 1:
            b, h0, a = evaluate()
            print(f"  epoch {ep:3d} loss {loss.item():.4f} | heldout FDTD artic err (cm): best-of-heads {b:.2f}  head0 {h0:.2f}  mean-of-heads {a:.2f}  ({time.time()-t0:.0f}s)", flush=True)
    mean_pred = (U.mean(0) - HO[0]).abs() * RANGE
    print(f"reference: predicting the training mean gives {mean_pred.mean().item():.2f} cm; uniform random guess about {(RANGE/3).mean().item():.2f} cm")
    torch.save(dict(state=net.state_dict(), heads=net.heads, hidden=384), "data/encoder.pt")
    print("saved data/encoder.pt")


if __name__ == "__main__":
    main()
