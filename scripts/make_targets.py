"""Render hidden-posture vowels with the full Rust FDTD voice (only FREE articulators vary).

Writes data/targets.json (hidden articulators + harmonic levels) for scripts/fit_harmonics.py.
"""
import json
import subprocess
import sys

import numpy as np

from diff_chimera.harmonics import harmonic_db
from diff_chimera.tract import NEUTRAL

FREE7 = ["jaw", "tb_x", "tb_y", "lip_ap", "lip_prot", "root", "larynx"]
CAM = dict(tb_x="tbX", tb_y="tbY", tt_x="ttX", tt_y="ttY", tt_curl="ttCurl", lip_ap="lipAp", lip_prot="lipProt", lip_width="lipWidth")
F0 = 110.0


def main(n=14, mode="closed"):
    """mode 'closed': velum closed (data/targets.json). 'nasal': velum open 0.25-0.9 cm^2 (data/targets_nasal.json)."""
    S = json.load(open("data/ref.json"))["samples"]
    hidden = [{**NEUTRAL, **{k: S[i]["artic"][k] for k in FREE7}} for i in range(n)]
    if mode == "nasal":
        rng = np.random.default_rng(3)
        for a in hidden:
            a["velum"] = float(rng.uniform(0.25, 0.9))
    jobs = [{"name": f"{mode}_h{i}", "artic": {CAM.get(k, k): v for k, v in a.items()}} for i, a in enumerate(hidden)]
    json.dump({"f0": F0, "seconds": 1.5, "body": "male", "jobs": jobs}, open("data/jobs.json", "w"))
    subprocess.run(["./exporter/target/release/render_vowel", "data/jobs.json", "data/wav"], check=True)
    out = []
    for i, a in enumerate(hidden):
        x = np.fromfile(f"data/wav/{mode}_h{i}.f32", dtype="<f4")
        if np.abs(x[-24000:]).max() < 1e-4:
            print(f"h{i}: silent render, skipped")
            continue
        fq, db = harmonic_db(x, F0)
        out.append(dict(name=f"h{i}", artic=a, freqs=fq.tolist(), db=db.tolist()))
    json.dump(dict(f0=F0, targets=out), open("data/targets.json" if mode == "closed" else "data/targets_nasal.json", "w"))
    print(f"{len(out)} valid targets")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 14, sys.argv[2] if len(sys.argv) > 2 else "closed")
