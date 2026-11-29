"""Fit a recording with the linear and the corrected model, then judge both with the FDTD voice.

usage: python scripts/compare_recording.py <wav> <t0> <t1> [n_segments] [steps] [restarts]
Metric that does not depend on the fitting model: render each fitted posture with the Rust FDTD
voice and compare its harmonic levels with the recording (gain and tilt removed, harmonics < 3.5 kHz).
"""
import json
import subprocess
import sys

import librosa
import numpy as np
import torch

from diff_chimera.correction import load_correction
from diff_chimera.fitting import FREE, HI, LO, SR, WIN, fit_one, harmonic_levels, peaks, refine_f0, to_artic
from diff_chimera.harmonics import harmonic_db
from diff_chimera.model import ChimeraVowel
from diff_chimera.tract import NEUTRAL
from fit_recording import pick_segments

CAM = dict(tb_x="tbX", tb_y="tbY", tt_x="ttX", tt_y="ttY", tt_curl="ttCurl", lip_ap="lipAp", lip_prot="lipProt", lip_width="lipWidth")


def affine_rmse(a, b, fq, f0):
    x = np.log2(fq / f0)
    A = np.stack([np.ones_like(x), x], 1)
    sol, *_ = np.linalg.lstsq(A, a - b, rcond=None)
    return float(np.sqrt(np.mean((a - b - A @ sol) ** 2)))


def main():
    a = sys.argv[1:]
    wav, t0, t1 = a[0], float(a[1]), float(a[2])
    n = int(a[3]) if len(a) > 3 else 8
    steps, restarts = (int(a[4]) if len(a) > 4 else 200), (int(a[5]) if len(a) > 5 else 5)
    y, _ = librosa.load(wav, sr=SR, mono=True)
    y = y / (np.abs(y).max() + 1e-9)
    m, net = ChimeraVowel("data/ref.json"), load_correction()
    segs = pick_segments(y, t0, t1, n)
    rows = []
    for e, tc, f0c in segs:
        seg = y[int(tc * SR) - WIN // 2: int(tc * SR) + WIN // 2]
        f0 = refine_f0(seg, f0c)
        fq, db = harmonic_levels(seg, f0)
        fq_t, db_t = torch.tensor(fq), torch.tensor(db)
        row = dict(t=tc, f0=float(f0), fq=fq, db=db)
        for name, c in (("linear", None), ("corrected", net)):
            tot, data, u = fit_one(m, fq_t, db_t, f0, steps, restarts, 10.0, 5.0, torch.Generator().manual_seed(0), corr=c)
            with torch.no_grad():
                fm = [round(x) for x in peaks(m.freqs, m([to_artic(u)])[0])[:3]]
            art = {k: LO[k] + (HI[k] - LO[k]) * u[i].item() for i, k in enumerate(FREE)}
            row[name] = dict(model_rmse=float(data**0.5), artic=art, formants=fm,
                             at_limit=[k for i, k in enumerate(FREE) if u[i].item() < 0.02 or u[i].item() > 0.98])
        rows.append(row)
        print(f"t={tc:5.2f}s f0={f0:5.1f}  model rmse: linear {row['linear']['model_rmse']:.1f} | corrected {row['corrected']['model_rmse']:.1f}", flush=True)

    # render both sets with the FDTD voice
    jobs = []
    for i, r in enumerate(rows):
        for name in ("linear", "corrected"):
            art = {**NEUTRAL, **r[name]["artic"]}
            jobs.append({"name": f"{name}_{i}", "f0": r["f0"], "artic": {CAM.get(k, k): v for k, v in art.items()}})
    json.dump({"f0": 110, "seconds": 1.2, "body": "male", "jobs": jobs}, open("data/rec_cmp_jobs.json", "w"))
    subprocess.run(["./exporter/target/release/render_vowel", "data/rec_cmp_jobs.json", "data/rec_cmp"], check=True)
    print("\nreal FDTD synth vs recording (harmonics < 3.5 kHz, gain+tilt removed):")
    tot = {"linear": [], "corrected": []}
    for i, r in enumerate(rows):
        line = f"t={r['t']:5.2f}s"
        for name in ("linear", "corrected"):
            x = np.fromfile(f"data/rec_cmp/{name}_{i}.f32", dtype="<f4")
            fs_, ds = harmonic_db(x, r["f0"], f_max=3500.0)
            k = min(len(ds), len(r["db"]))
            e = affine_rmse(r["db"][:k], ds[:k], np.asarray(r["fq"][:k]), r["f0"])
            tot[name].append(e)
            lim = ",".join(r[name]["at_limit"]) or "-"
            line += f" | {name}: {e:4.1f} dB  F={r[name]['formants']}  at-limit: {lim}"
        print(line)
    for name in tot:
        print(f"MEAN {name}: FDTD-vs-recording {np.mean(tot[name]):.2f} dB   (model-reported {np.mean([r[name]['model_rmse'] for r in rows]):.2f} dB)")
    json.dump([{k: v for k, v in r.items() if k not in ("fq", "db")} for r in rows], open("data/rec_cmp.json", "w"), indent=1)


if __name__ == "__main__":
    main()
