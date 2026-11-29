"""Fit methods on a real recording, judged by the real FDTD voice (independent of the fitting model).

usage: python scripts/eval_recording_methods.py <wav> <t0> <t1> [n_segments] [steps]
Methods: A gradient (neutral+restarts), D encoder only, C encoder+refine with channel EQ, E encoder+refine without EQ.
Judge: render each fitted posture with the Rust voice and compare its harmonics with the recording's, gain+tilt
removed (affine), and also with 3 smooth EQ shapes allowed (the recording's channel is unknown).
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
import torch

from diff_chimera.correction import load_correction
from diff_chimera.fitting import FREE, HI, LO, SR, WIN, eq_basis, fit_one, harmonic_levels, peaks, refine_f0, to_artic
from diff_chimera.harmonics import harmonic_db
from diff_chimera.inversion import encoder_input, load_encoder, pad_harmonics
from diff_chimera.model import ChimeraVowel
from diff_chimera.tract import NEUTRAL
from fit_recording import pick_segments

CAM = dict(tb_x="tbX", tb_y="tbY", tt_x="ttX", tt_y="ttY", tt_curl="ttCurl", lip_ap="lipAp", lip_prot="lipProt", lip_width="lipWidth")
G = {}
METHODS = ["A gradient", "D encoder only", "C encoder+refine+EQ", "E encoder+refine"]


def _init():
    torch.set_num_threads(1)
    G["m"], G["corr"], G["enc"] = ChimeraVowel("data/ref.json"), load_correction(), load_encoder()


def job(args):
    fq, db, f0, steps = args
    m, corr, enc = G["m"], G["corr"], G["enc"]
    fq_t, db_t = torch.tensor(fq), torch.tensor(db)
    with torch.no_grad():
        P = pad_harmonics([fq], [db], [f0])
        inits = list(enc(encoder_input(P[1], P[3], P[0], P[2]))[0])
    g = lambda: torch.Generator().manual_seed(0)
    out, t0 = {}, time.time()
    _, _, u = fit_one(m, fq_t, db_t, f0, steps, 4, 10.0, 5.0, g(), corr=corr); out[METHODS[0]] = u
    _, _, u = fit_one(m, fq_t, db_t, f0, 0, 0, 10.0, 5.0, g(), corr=corr, eq_k=3, inits=inits); out[METHODS[1]] = u
    _, _, u = fit_one(m, fq_t, db_t, f0, 60, 0, 10.0, 5.0, g(), corr=corr, eq_k=3, inits=inits, lr=0.03); out[METHODS[2]] = u
    _, _, u = fit_one(m, fq_t, db_t, f0, 60, 0, 10.0, 5.0, g(), corr=corr, eq_k=0, inits=inits, lr=0.03); out[METHODS[3]] = u
    res = {}
    for k, u in out.items():
        with torch.no_grad():
            fm = [round(x) for x in peaks(m.freqs, m([to_artic(u)])[0])[:3]]
        res[k] = dict(artic={n: LO[n] + (HI[n] - LO[n]) * u[i].item() for i, n in enumerate(FREE)}, formants=fm,
                      at_limit=[n for i, n in enumerate(FREE) if u[i].item() < 0.02 or u[i].item() > 0.98])
    return res


def ridge_rmse(a, b, fq, f0, k):
    A = eq_basis(torch.tensor(fq), f0, k).numpy()
    reg = np.diag([0.0, 0.0] + [2.0] * k)
    y = a - b
    x = np.linalg.solve(A.T @ A + reg, A.T @ y)
    return float(np.sqrt(np.mean((y - A @ x) ** 2)))


def main():
    a = sys.argv[1:]
    wav, t0, t1 = a[0], float(a[1]), float(a[2])
    n, steps = (int(a[3]) if len(a) > 3 else 8), (int(a[4]) if len(a) > 4 else 100)
    y, _ = librosa.load(wav, sr=SR, mono=True)
    y = y / (np.abs(y).max() + 1e-9)
    segs = pick_segments(y, t0, t1, n)
    data = []
    for e, tc, f0c in segs:
        seg = y[int(tc * SR) - WIN // 2: int(tc * SR) + WIN // 2]
        f0 = float(refine_f0(seg, f0c))
        fq, db = harmonic_levels(seg, f0)
        data.append((tc, f0, fq, db))
    t = time.time()
    with ProcessPoolExecutor(min(n, 12), initializer=_init) as ex:
        fits = list(ex.map(job, [(fq, db, f0, steps) for tc, f0, fq, db in data]))
    print(f"fits for {len(data)} segments in {time.time() - t:.0f}s")
    jobs = [{"name": f"{mi}_{i}", "f0": data[i][1], "artic": {CAM.get(k, k): v for k, v in {**NEUTRAL, **fits[i][mn]["artic"]}.items()}}
            for i in range(len(data)) for mi, mn in enumerate(METHODS)]
    json.dump({"f0": 110, "seconds": 1.2, "body": "male", "jobs": jobs}, open("data/rec_methods_jobs.json", "w"))
    subprocess.run(["./exporter/target/release/render_vowel", "data/rec_methods_jobs.json", "data/rec_methods"], check=True)
    score = {mn: {"affine": [], "eq3": [], "limits": 0} for mn in METHODS}
    print("\nreal FDTD synth vs recording, per segment (affine / with 3 EQ shapes):")
    for i, (tc, f0, fq, db) in enumerate(data):
        line = f"t={tc:5.2f}s"
        for mi, mn in enumerate(METHODS):
            x = np.fromfile(f"data/rec_methods/{mi}_{i}.f32", dtype="<f4")
            _, ds = harmonic_db(x, f0, f_max=3500.0)
            k = min(len(ds), len(db))
            e0, e3 = ridge_rmse(np.asarray(db[:k]), ds[:k], np.asarray(fq[:k]), f0, 0), ridge_rmse(np.asarray(db[:k]), ds[:k], np.asarray(fq[:k]), f0, 3)
            score[mn]["affine"].append(e0); score[mn]["eq3"].append(e3); score[mn]["limits"] += len(fits[i][mn]["at_limit"])
            line += f" | {mn[:1]} {e0:4.1f}/{e3:4.1f}"
        print(line)
    print("\nMEAN over segments (affine / with EQ shapes), parameters at a search limit:")
    for mn in METHODS:
        s = score[mn]
        print(f"  {mn:22s} {np.mean(s['affine']):.2f} dB / {np.mean(s['eq3']):.2f} dB    at-limit count {s['limits']}")
    json.dump(dict(fits=fits, score=score), open("data/rec_methods.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
