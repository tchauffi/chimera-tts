"""Train GeomNet (articulators -> tube geometry) on exact geometry from the Rust engine.

usage: python scripts/train_geomnet.py [n_speech] [n_uniform] [epochs] [body]
With "body": GeomNet v2, conditioned on the body's anatomy (body.py). Every posture gets a random body (10% presets,
45% male/female/child blends with 2% jitter, 45% uniform over the anatomy ranges), labels from geom_body (fixed 18 + 18
grid); validation per preset body and on random bodies, the |H| error with the airway scaled to each body.
Writes data/geomnet_body.pt.
Samples: realized articulator frames from the speech dataset (data/ds, train split), the same perturbed, and uniform
samples over the articulator ranges. Labels: exporter/src/bin/geom_batch.rs (exact, no slew limit).
Validation (held-out test-split speech frames): area error, and the error it causes in the transfer function |H(f)|.
Writes data/geomnet.pt.
"""
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from diff_chimera.elements import linear_elements
from diff_chimera.geomnet import A_MAX, A_MIN, ENGINE_NAMES, GeomNet, assemble
from diff_chimera.model import ChimeraVowel
from diff_chimera.transfer import transfer_function

GEOM = "./exporter/target/release/geom_batch"
GEOM_BODY = "./exporter/target/release/geom_body"
LO, HI = np.array(A_MIN), np.array(A_MAX)


def exact(X, tag):
    """Exact geometry for X [N,17] (parallel geom_batch). Returns [N,75]."""
    parts = np.array_split(X.astype(np.float32), 14)

    def one(i):
        fi, fo = f"data/_gb_{tag}_{i}.in", f"data/_gb_{tag}_{i}.out"
        parts[i].tofile(fi)
        subprocess.run([GEOM_BODY if parts[i].shape[1] == 21 else GEOM, fi, fo], check=True)
        y = np.fromfile(fo, dtype="<f4").reshape(len(parts[i]), -1)
        os.remove(fi); os.remove(fo)
        return y

    with ThreadPoolExecutor(14) as ex:
        return np.concatenate(list(ex.map(one, range(len(parts)))))


def speech_frames(split):
    cols = json.load(open("data/ds/columns.json"))
    idx = [cols.index(f"x_{n}") for n in ENGINE_NAMES]
    man = {j["name"]: j["split"] for j in map(json.loads, open("data/ds/manifest.jsonl"))}
    out = []
    for f in sorted(glob.glob("data/ds/shard_*.npz")):
        z = np.load(f)
        fr, off = z["frames"], z["frame_off"]
        for k, name in enumerate(z["names"]):
            if man[str(name)] == split:
                out.append(fr[off[k]:off[k + 1], idx])
    return np.concatenate(out).astype(np.float64)


def sample_bodies(n, rng):
    from diff_chimera.body import ANATOMY, ANATOMY_HI, ANATOMY_LO, PRESETS, mix
    lo = np.array([ANATOMY_LO[k] for k in ANATOMY]); hi = np.array([ANATOMY_HI[k] for k in ANATOMY])
    out = []
    for _ in range(n):
        u = rng.random()
        if u < 0.1:
            b = PRESETS[["male", "female", "child"][rng.integers(3)]]; v = np.array([b[k] for k in ANATOMY])
        elif u < 0.55:
            b = mix(rng.random(), rng.random() ** 2); v = np.array([b[k] for k in ANATOMY]) * (1 + 0.02 * rng.normal(size=4))
        else:
            v = lo + (hi - lo) * rng.random(4)
        out.append(np.clip(v, lo, hi))
    return np.array(out)


def with_bodies(X, rng, n_bodies):
    """Pair each posture with one of n_bodies random bodies; rows sorted by body (geom_body reuses the tract)."""
    B = sample_bodies(n_bodies, rng)
    idx = np.sort(rng.integers(0, n_bodies, len(X)))
    return np.hstack([X, B[idx]])


def main():
    n_speech = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    n_uni = int(sys.argv[2]) if len(sys.argv) > 2 else 500_000
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    BODY = len(sys.argv) > 4 and sys.argv[4] == "body"
    if BODY:
        return main_body(n_speech, n_uni, epochs)
    rng = np.random.default_rng(0)
    t0 = time.time()
    tr = speech_frames("train"); te = speech_frames("test")
    tr = tr[rng.choice(len(tr), min(n_speech, len(tr)), replace=False)]
    pert = tr[rng.choice(len(tr), n_speech // 3)] + rng.normal(0, 1, (n_speech // 3, 17)) * 0.08 * (HI - LO)
    uni = LO + (HI - LO) * rng.random((n_uni, 17))
    X = np.clip(np.concatenate([tr, pert, uni]), LO, HI)
    te = np.clip(te[rng.choice(len(te), min(20000, len(te)), replace=False)], LO, HI)
    print(f"samples: {len(tr)} speech + {len(pert)} perturbed + {len(uni)} uniform; {len(te)} held-out speech frames", flush=True)
    Y = exact(X, "tr"); Yte = exact(te, "te")
    print(f"exact geometry for {len(X) + len(te)} postures in {time.time() - t0:.0f}s", flush=True)

    dev = "cuda"
    Xt, Yt = torch.tensor(X, dtype=torch.float32, device=dev), torch.tensor(Y, dtype=torch.float32, device=dev)
    Xv, Yv = torch.tensor(te, dtype=torch.float32, device=dev), torch.tensor(Yte, dtype=torch.float32, device=dev)
    net = GeomNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-6)
    steps_per = len(X) // 8192
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * steps_per, pct_start=0.1)

    def loss_fn(o, y):
        sa, smin = torch.sqrt(y[:, :36].clamp_min(0)), torch.sqrt(y[:, 36:72].clamp_min(0))
        l_area = torch.nn.functional.smooth_l1_loss(o["sqrt_area"], sa, beta=0.05)
        l_min = torch.nn.functional.smooth_l1_loss(o["sqrt_min"], smin, beta=0.05)
        l_len = torch.nn.functional.smooth_l1_loss(o["ph_len"], y[:, 72], beta=0.05) + torch.nn.functional.smooth_l1_loss(o["or_len"], y[:, 73], beta=0.05)
        return l_area + 0.5 * l_min + 0.5 * l_len

    for ep in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        net.train()
        for i in range(steps_per):
            b = perm[i * 8192:(i + 1) * 8192]
            loss = loss_fn(net(Xt[b]), Yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                o = net(Xv)
                err = (o["area"] - Yv[:, :36]).abs()
                closed_true = Yv[:, :36] == 0
                print(f"  epoch {ep:2d} loss {loss.item():.4f} | held-out speech: area MAE {err.mean():.3f} cm2, 99th pct {err.flatten().quantile(0.99):.3f}; "
                      f"closures {int(closed_true.sum())} true, predicted < 0.01 cm2 on {float((o['area'][closed_true] < 0.01).float().mean()) * 100:.0f}% of them; "
                      f"length MAE {(o['ph_len'] - Yv[:, 72]).abs().mean():.3f}/{(o['or_len'] - Yv[:, 73]).abs().mean():.3f} cm ({time.time() - t0:.0f}s)", flush=True)
    torch.save(dict(state=net.state_dict(), hidden=512, depth=4), "data/geomnet.pt")

    # downstream: the transfer function from exact vs predicted geometry, held-out speech postures (voiced: no closure)
    m = ChimeraVowel("data/ref.json")
    from diff_chimera.elements import Static
    from diff_chimera.transfer import Topology
    d = json.load(open("data/ref.json"))
    topo, st = Topology.from_dump(d, dtype=torch.float32, device=dev), Static.from_dump(d, dtype=torch.float32, device=dev)
    open_ = (Yv[:, :36] > 0.05).all(1)
    sel = torch.nonzero(open_)[:4000, 0]
    freqs = torch.tensor(np.geomspace(60, 5000, 200), dtype=torch.float32, device=dev)

    def H(area36, ph_len, or_len, velum):
        a, dx, p = assemble(m, area36, ph_len, or_len, velum)
        el = linear_elements(st, a, dx, p, hard=True)
        return transfer_function(topo, el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], freqs)

    with torch.no_grad():
        o = net(Xv[sel])
        vel = Xv[sel, 11]
        h_true = H(Yv[sel, :36], Yv[sel, 72], Yv[sel, 73], vel)
        h_pred = H(o["area"], o["ph_len"], o["or_len"], vel)
        db = (20 * torch.log10(h_pred / h_true)).abs()
        per = db.mean(1)
    print(f"\ntransfer-function error from predicted geometry ({len(sel)} open held-out postures, 60-5000 Hz): "
          f"mean {db.mean():.2f} dB, median per posture {per.median():.2f} dB, 95th pct per posture {per.quantile(0.95):.2f} dB")
    t_exact = time.time();
    with torch.no_grad():
        for _ in range(10): net(Xv[:4000])
        torch.cuda.synchronize()
    print(f"speed: {4000 * 10 / (time.time() - t_exact):.0f} postures/s on GPU (exact Python geometry: ~30 per s)")


def main_body(n_speech, n_uni, epochs):
    from diff_chimera.body import ANATOMY, PRESETS, scale_static
    rng = np.random.default_rng(0)
    t0 = time.time()
    tr = speech_frames("train"); te = speech_frames("test")
    tr = tr[rng.choice(len(tr), min(n_speech, len(tr)), replace=False)]
    pert = tr[rng.choice(len(tr), n_speech // 3)] + rng.normal(0, 1, (n_speech // 3, 17)) * 0.08 * (HI - LO)
    uni = LO + (HI - LO) * rng.random((n_uni, 17))
    X = np.clip(np.concatenate([tr, pert, uni]), LO, HI)
    X = X[rng.permutation(len(X))]
    X = with_bodies(X, rng, 4000)
    te = np.clip(te[rng.choice(len(te), min(8000, len(te)), replace=False)], LO, HI)
    tests = {name: np.hstack([te, np.tile([PRESETS[name][k] for k in ANATOMY], (len(te), 1))]) for name in ("male", "female", "child")}
    tests["random"] = with_bodies(te, rng, 200)
    print(f"samples: {len(X)} postures with 4000 random bodies; held-out: {len(te)} speech frames x (3 presets + random bodies)", flush=True)
    Y = exact(X, "tr"); Yte = {k: exact(v, "te_" + k) for k, v in tests.items()}
    print(f"exact geometry in {time.time() - t0:.0f}s", flush=True)
    dev = "cuda"
    Xt, Yt = torch.tensor(X, dtype=torch.float32, device=dev), torch.tensor(Y, dtype=torch.float32, device=dev)
    net = GeomNet(768, 5, n_body=4).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-6)
    steps_per = len(X) // 8192
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * steps_per, pct_start=0.1)

    def loss_fn(o, y):
        sa, smin = torch.sqrt(y[:, :36].clamp_min(0)), torch.sqrt(y[:, 36:72].clamp_min(0))
        l = torch.nn.functional.smooth_l1_loss(o["sqrt_area"], sa, beta=0.05) + 0.5 * torch.nn.functional.smooth_l1_loss(o["sqrt_min"], smin, beta=0.05)
        return l + 0.5 * (torch.nn.functional.smooth_l1_loss(o["ph_len"], y[:, 72], beta=0.05) + torch.nn.functional.smooth_l1_loss(o["or_len"], y[:, 73], beta=0.05))

    def evaluate():
        net.eval(); out = {}
        with torch.no_grad():
            for name, Xv in tests.items():
                Xv = torch.tensor(Xv, dtype=torch.float32, device=dev); Yv = torch.tensor(Yte[name], dtype=torch.float32, device=dev)
                o = net(Xv[:, :17], Xv[:, 17:])
                closed = Yv[:, :36] == 0
                out[name] = (float((o["area"] - Yv[:, :36]).abs().mean()), float((o["area"][closed] < 0.01).float().mean()) if closed.any() else 1.0,
                             float((o["ph_len"] - Yv[:, 72]).abs().mean()), float((o["or_len"] - Yv[:, 73]).abs().mean()))
        net.train()
        return out

    for ep in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(steps_per):
            b = perm[i * 8192:(i + 1) * 8192]
            loss = loss_fn(net(Xt[b, :17], Xt[b, 17:]), Yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            ev = evaluate()
            print(f"  epoch {ep:2d} loss {loss.item():.4f} | " + " | ".join(f"{k}: area MAE {a:.3f} cm2, closures {100 * c:.0f}%, len {pl:.3f}/{ol:.3f}" for k, (a, c, pl, ol) in ev.items())
                  + f" ({time.time() - t0:.0f}s)", flush=True)
    torch.save(dict(state=net.state_dict(), hidden=768, depth=5, n_body=4), "data/geomnet_body.pt")
    # |H| error with the airway scaled to each body, open postures
    m = ChimeraVowel("data/ref.json")
    from diff_chimera.elements import Static
    from diff_chimera.transfer import Topology
    d = json.load(open("data/ref.json"))
    topo, st = Topology.from_dump(d, dtype=torch.float32, device=dev), Static.from_dump(d, dtype=torch.float32, device=dev)
    freqs = torch.tensor(np.geomspace(60, 5000, 200), dtype=torch.float32, device=dev)
    net.eval()
    for name, Xv in tests.items():
        Xv = torch.tensor(Xv, dtype=torch.float32, device=dev); Yv = torch.tensor(Yte[name], dtype=torch.float32, device=dev)
        sel = torch.nonzero((Yv[:, :36] > 0.05).all(1))[:3000, 0]
        k = Xv[sel, 17]

        def H(area36, ph_len, or_len):
            a, dx, p = assemble(m, area36, ph_len, or_len, Xv[sel, 11], scale=k)
            el = linear_elements(scale_static(st, k), a, dx, p, hard=True)
            return transfer_function(topo, el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], freqs)

        with torch.no_grad():
            o = net(Xv[sel, :17], Xv[sel, 17:])
            db = (20 * torch.log10(H(o["area"], o["ph_len"], o["or_len"]) / H(Yv[sel, :36], Yv[sel, 72], Yv[sel, 73]))).abs()
            per = db.mean(1)
        print(f"  |H| error, {name:6s} body ({len(sel)} open held-out postures, 60-5000 Hz): mean {db.mean():.2f} dB, "
              f"median per posture {per.median():.2f}, 95th pct {per.quantile(0.95):.2f}", flush=True)


if __name__ == "__main__":
    main()
