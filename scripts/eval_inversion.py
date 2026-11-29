"""Gradient fit vs encoder-initialised fit, with and without a channel-EQ model, on synthetic FDTD targets.

usage: python scripts/eval_inversion.py [steps] [targets.json] [clean,distorted]
Targets: data/targets.json (hidden postures rendered by the FDTD voice; h10 is anomalous and skipped).
Conditions: 'clean', and 'distorted' (random Gaussian-bump coloration of +-4 dB plus 1.5 dB noise: a different
family from the cosine shapes the EQ model uses). All jobs run in parallel.
"""
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from diff_chimera.correction import load_correction
from diff_chimera.fitting import FREE, HI, LO, fit_one, objective, peaks, to_artic
from diff_chimera.inversion import encoder_input, load_encoder, pad_harmonics
from diff_chimera.model import ChimeraVowel

TARGETS = sys.argv[2] if len(sys.argv) > 2 else "data/targets.json"
RANGE = np.array([HI[k] - LO[k] for k in FREE])
G = {}


def _init():
    torch.set_num_threads(1)
    G["m"], G["corr"], G["enc"] = ChimeraVowel("data/ref.json"), load_correction(), load_encoder()
    G["D"] = json.load(open(TARGETS))


def distort(fq, seed):
    g = np.random.default_rng(seed)
    out = np.zeros(len(fq))
    for _ in range(3):
        c, w, a = g.uniform(math.log(150), math.log(3300)), g.uniform(0.3, 0.9), g.uniform(-4, 4)
        out += a * np.exp(-0.5 * ((np.log(fq) - c) / w) ** 2)
    return out + g.normal(0, 1.5, len(fq))


def job(args):
    ti, cond, steps = args
    m, corr, enc, D = G["m"], G["corr"], G["enc"], G["D"]
    tg, f0 = D["targets"][ti], D["f0"]
    fq_all = np.array(tg["freqs"]); sel = fq_all <= 3500
    fq, db = fq_all[sel], np.array(tg["db"])[sel]
    if cond == "distorted":
        db = db + distort(fq, 1000 + ti)
    fq_t, db_t = torch.tensor(fq), torch.tensor(db)
    hidden = torch.tensor([(tg["artic"][k] - LO[k]) / (HI[k] - LO[k]) for k in FREE], dtype=torch.float64)
    with torch.no_grad():
        ft = peaks(m.freqs, m([to_artic(hidden)])[0])[:3]
        P = pad_harmonics([fq], [db], [f0])
        props = enc(encoder_input(P[1], P[3], P[0], P[2]))[0]  # [heads, 7]
    inits = [p for p in props]
    res = {}

    def score(name, u, t0, data):
        with torch.no_grad():
            ff = peaks(m.freqs, m([to_artic(u)])[0])[:3]
        err = (np.abs(u.numpy() - hidden.numpy()) * RANGE)
        res[name] = dict(artic=float(err.mean()), formant=float(np.mean([abs(x - y) / y for x, y in zip(ff, ft)])),
                         rmse=float(data**0.5), secs=time.time() - t0, per=err.tolist())

    gen = lambda: torch.Generator().manual_seed(0)
    t0 = time.time(); _, d, u = fit_one(m, fq_t, db_t, f0, steps, 4, 10.0, 5.0, gen(), corr=corr, eq_k=0); score("A gradient, no EQ", u, t0, d)
    t0 = time.time(); _, d, u = fit_one(m, fq_t, db_t, f0, steps, 4, 10.0, 5.0, gen(), corr=corr, eq_k=3); score("B gradient + EQ", u, t0, d)
    t0 = time.time(); _, d, u = fit_one(m, fq_t, db_t, f0, 0, 0, 10.0, 5.0, gen(), corr=corr, eq_k=3, inits=inits); score("D encoder only (pick head)", u, t0, d)
    t0 = time.time(); _, d, u = fit_one(m, fq_t, db_t, f0, 60, 0, 10.0, 5.0, gen(), corr=corr, eq_k=3, inits=inits, lr=0.03); score("C encoder + refine + EQ", u, t0, d)
    t0 = time.time(); _, d, u = fit_one(m, fq_t, db_t, f0, 60, 0, 10.0, 5.0, gen(), corr=corr, eq_k=0, inits=inits, lr=0.03); score("E encoder + refine, no EQ", u, t0, d)
    return ti, cond, res


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    D = json.load(open(TARGETS))
    conds = (sys.argv[3] if len(sys.argv) > 3 else "clean,distorted").split(",")
    tis = [i for i, t in enumerate(D["targets"]) if t["name"] != "h10"]
    jobs = [(ti, c, steps) for c in conds for ti in tis]
    t0 = time.time()
    with ProcessPoolExecutor(12, initializer=_init) as ex:
        out = list(ex.map(job, jobs))
    print(f"{len(jobs)} jobs in {time.time() - t0:.0f}s\n")
    for cond in conds:
        print(f"== {cond} targets (n={len(tis)})")
        names = list(out[0][2].keys())
        for nme in names:
            rows = [r[nme] for ti, c, r in out if c == cond]
            per = np.mean([r["per"] for r in rows], 0)
            print(f"  {nme:28s} artic err {np.mean([r['artic'] for r in rows]):.2f} cm | formants {100*np.mean([r['formant'] for r in rows]):4.1f}% | "
                  f"fit rmse {np.mean([r['rmse'] for r in rows]):.2f} dB | {np.mean([r['secs'] for r in rows]):4.1f} s/target")
            print(f"  {'':28s} per-artic cm: " + " ".join(f"{k}={v:.2f}" for k, v in zip(FREE, per)))
    json.dump([(ti, c, r) for ti, c, r in out], open(TARGETS.replace(".json", "_eval.json"), "w"))


if __name__ == "__main__":
    main()
