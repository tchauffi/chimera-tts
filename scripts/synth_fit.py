"""Render the postures in data/rec_fit.json with the Rust FDTD voice and check them against the recording.

usage: python scripts/synth_fit.py <recording.wav>   (the recording the postures were fitted to)
"""
import json
import subprocess
import sys

import librosa
import numpy as np
import soundfile as sf
import torch

from diff_chimera.harmonics import harmonic_db, lstsq_gain_tilt
from diff_chimera.tract import NEUTRAL

CAM = dict(tb_x="tbX", tb_y="tbY", tt_x="ttX", tt_y="ttY", tt_curl="ttCurl", lip_ap="lipAp", lip_prot="lipProt", lip_width="lipWidth")
FS = 48000
fits = json.load(open("data/rec_fit.json"))
jobs = [{"name": f"s{i}", "f0": f["f0"], "artic": {CAM.get(k, k): v for k, v in {**NEUTRAL, **f["artic"]}.items()}} for i, f in enumerate(fits)]
json.dump({"f0": 110, "seconds": 1.0, "body": "male", "jobs": jobs}, open("data/synth_jobs.json", "w"))
subprocess.run(["./exporter/target/release/render_vowel", "data/synth_jobs.json", "data/synth"], check=True)

rec, _ = librosa.load(sys.argv[1], sr=FS, mono=True)
rec /= np.abs(rec).max()
parts, gap = [], np.zeros(int(0.15 * FS), dtype=np.float32)
for i, f in enumerate(fits):
    x = np.fromfile(f"data/synth/s{i}.f32", dtype="<f4")
    seg = x[int(0.3 * FS):]  # drop the onset
    seg = seg / (np.abs(seg).max() + 1e-9) * 0.5
    fade = np.hanning(2 * int(0.03 * FS))
    seg[: len(fade) // 2] *= fade[: len(fade) // 2]; seg[-len(fade) // 2:] *= fade[len(fade) // 2:]
    sf.write(f"data/synth/s{i}.wav", seg, FS)
    parts += [seg.astype(np.float32), gap]
    # compare harmonic envelope: FDTD render vs recording segment (gain/tilt removed)
    fq, db_s = harmonic_db(x, f["f0"], f_max=3500)
    c = int(f["t"] * FS)
    r = rec[c - 1920: c + 1920]
    w = np.hanning(len(r)); S = np.abs(np.fft.rfft(r * w)); ff = np.fft.rfftfreq(len(r), 1 / FS)
    db_r = np.array([20 * np.log10(S[max(np.argmin(abs(ff - h)) - 2, 0): np.argmin(abs(ff - h)) + 3].max() + 1e-9) for h in fq])
    x_ = torch.log2(torch.tensor(fq / f["f0"]))
    A = torch.stack([torch.ones_like(x_), x_], 1)
    y = torch.tensor(db_r - db_s)
    sol = torch.linalg.lstsq(A, y[:, None]).solution
    res = (y - (A @ sol)[:, 0])
    print(f"s{i} t={f['t']:.2f}s f0={f['f0']:.0f}Hz: linear-model fit {f['rmse']:.1f} dB | real FDTD synth vs recording {res.pow(2).mean().sqrt():.1f} dB")
sf.write("data/synth/fit_sequence.wav", np.concatenate(parts), FS)
print("wrote data/synth/fit_sequence.wav", round(sum(len(p) for p in parts) / FS, 1), "s")
