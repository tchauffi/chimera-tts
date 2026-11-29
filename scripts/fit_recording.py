"""Fit the differentiable CHIMERA vowel model to steady voiced stretches of a real recording.

usage: python scripts/fit_recording.py <wav> <t_start> <t_end> [n_segments] [steps] [restarts]
Per segment: refine f0, measure harmonic levels (80 ms Hann), fit 7 articulators (+ closed-form
source gain/tilt) with restarts and priors. Writes data/rec_fit.json and data/rec_fit.png.
"""
import json
import sys

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from diff_chimera.fitting import FREE, HI, LO, SR, WIN, fit_one, harmonic_levels, peaks, refine_f0, to_artic
from diff_chimera.harmonics import lstsq_gain_tilt, predict_db
from diff_chimera.model import ChimeraVowel

def pick_segments(y, t0, t1, n):
    f0, vf, _ = librosa.pyin(y[int(t0 * SR): int(t1 * SR)], fmin=70, fmax=250, sr=SR, frame_length=1024, hop_length=160)
    rms = librosa.feature.rms(y=y[int(t0 * SR): int(t1 * SR)], frame_length=640, hop_length=160)[0]
    ok = ~np.isnan(f0)
    runs, i = [], 0
    while i < len(f0):
        if ok[i]:
            j = i
            while j + 1 < len(f0) and ok[j + 1] and abs(np.log(f0[j + 1] / f0[j])) < 0.06:
                j += 1
            if j - i + 1 >= 12:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    cands = []
    for i, j in runs:
        c = (i + j) // 2
        a, b = c - 4, c + 4
        win = f0[a:b]
        if np.ptp(win) / np.mean(win) < 0.06:
            cands.append((float(rms[a:b].mean()), t0 + c * 0.01, float(np.nanmean(win))))
    cands.sort(reverse=True)
    return sorted(cands[:n], key=lambda x: x[1])


def main():
    a = sys.argv[1:]
    wav, t0, t1 = a[0], float(a[1]), float(a[2])
    n = int(a[3]) if len(a) > 3 else 8
    steps, restarts = (int(a[4]) if len(a) > 4 else 200), (int(a[5]) if len(a) > 5 else 5)
    y, _ = librosa.load(wav, sr=SR, mono=True)
    y = y / (np.abs(y).max() + 1e-9)
    m = ChimeraVowel("data/ref.json")
    gen = torch.Generator().manual_seed(0)
    segs = pick_segments(y, t0, t1, n)
    print(f"{len(segs)} steady voiced segments")
    out, fig_rows = [], []
    for e, tc, f0c in segs:
        i0 = int(tc * SR) - WIN // 2
        seg = y[i0: i0 + WIN]
        f0 = refine_f0(seg, f0c)
        fq, db = harmonic_levels(seg, f0)
        fq_t, db_t = torch.tensor(fq), torch.tensor(db)
        tot, data, u = fit_one(m, fq_t, db_t, f0, steps, restarts, 10.0, 5.0, gen)
        with torch.no_grad():
            mag = m([to_artic(u)], freqs=fq_t)[0]
            base = predict_db(mag, fq_t, torch.tensor(0.0), torch.tensor(0.0), f0)
            g, tl = lstsq_gain_tilt(base, db_t, fq_t, f0)
            fit_db = (base + g + tl * torch.log2(fq_t / f0)).numpy()
            fm = [round(x) for x in peaks(m.freqs, m([to_artic(u)])[0])[:3]]
        art = {k: round(LO[k] + (HI[k] - LO[k]) * u[i].item(), 3) for i, k in enumerate(FREE)}
        print(f"t={tc:5.2f}s f0={f0:5.1f}Hz  rmse {data**0.5:5.2f} dB  F1-3 {fm}  tilt {tl:.1f} dB/oct")
        print("    ", art)
        out.append(dict(t=tc, f0=float(f0), rmse=float(data**0.5), formants=fm, artic=art, tilt=float(tl)))
        fig_rows.append((tc, f0, fq, db - db.mean(), fit_db - fit_db.mean()))
    json.dump(out, open("data/rec_fit.json", "w"), indent=1)
    cols = 4
    rows = (len(fig_rows) + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(14, 3 * rows), squeeze=False)
    for k, (tc, f0, fq, d, f) in enumerate(fig_rows):
        x = ax[k // cols][k % cols]
        x.plot(fq, d, "o-", ms=3, label="recording"); x.plot(fq, f, "-", label="fit")
        x.set_title(f"t={tc:.2f}s f0={f0:.0f}Hz rmse {out[k]['rmse']:.1f} dB", fontsize=9); x.set_xlabel("Hz")
    ax[0][0].legend()
    plt.tight_layout(); plt.savefig("data/rec_fit.png", dpi=70)


if __name__ == "__main__":
    main()
