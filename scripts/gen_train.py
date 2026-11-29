"""Generate FDTD harmonic-level data: random postures (FREE articulators) x random f0.

usage: python scripts/gen_train.py <n> <seed> <out.npz>
Renders with the Rust voice (8 parallel shards), keeps harmonic levels up to 3.5 kHz.
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from diff_chimera.harmonics import harmonic_db
from diff_chimera.tract import NEUTRAL  # noqa: E402

from diff_chimera.fitting import FREE, HI, LO, sample_u
CAM = dict(tb_x="tbX", tb_y="tbY", tt_x="ttX", tt_y="ttY", tt_curl="ttCurl", lip_ap="lipAp", lip_prot="lipProt", lip_width="lipWidth")
HMAX = 40


def shard(args):
    idx, U, F0 = args
    with tempfile.TemporaryDirectory() as d:
        jobs = []
        for i, (u, f0) in zip(idx, zip(U, F0)):
            a = {**NEUTRAL, **{k: LO[k] + (HI[k] - LO[k]) * u[j] for j, k in enumerate(FREE)}}
            jobs.append({"name": f"j{i}", "f0": float(f0), "artic": {CAM.get(k, k): v for k, v in a.items()}})
        json.dump({"f0": 110, "seconds": 1.2, "jobs": jobs}, open(f"{d}/jobs.json", "w"))
        subprocess.run(["./exporter/target/release/render_vowel", f"{d}/jobs.json", f"{d}/w"], check=True)
        out = []
        for i, u, f0 in zip(idx, U, F0):
            x = np.fromfile(f"{d}/w/j{i}.f32", dtype="<f4")
            if np.abs(x[-24000:]).max() < 1e-4 or np.isnan(x).any():
                continue
            fq, db = harmonic_db(x, float(f0), f_max=3500.0)
            out.append((i, u, float(f0), db))
        return out


def main():
    n, seed, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rng = np.random.default_rng(seed)
    U = sample_u(rng, n)
    F0 = rng.uniform(95.0, 180.0, n)
    chunks = [(list(range(i, min(i + 50, n))), U[i:i + 50], F0[i:i + 50]) for i in range(0, n, 50)]
    with ThreadPoolExecutor(8) as ex:
        res = [r for part in ex.map(shard, chunks) for r in part]
    res.sort(key=lambda r: r[0])
    m = len(res)
    H = np.full((m, HMAX), np.nan)
    for k, (_, _, _, db) in enumerate(res):
        H[k, : len(db)] = db[:HMAX]
    np.savez(path, u=np.array([r[1] for r in res]), f0=np.array([r[2] for r in res]), db=H)
    print(f"kept {m}/{n} renders -> {path}")


if __name__ == "__main__":
    main()
