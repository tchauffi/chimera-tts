"""Linear model vs corrected model: articulator recovery on synthetic FDTD targets (data/targets.json).

usage: python scripts/compare_correction.py [n_targets] [steps] [restarts]
Harmonics above 3.5 kHz are dropped for both (the net was trained up to 3.5 kHz).
"""
import json
import sys
import time

import torch

from diff_chimera.correction import load_correction
from diff_chimera.fitting import FREE, HI, LO, fit_one, objective, peaks, to_artic
from diff_chimera.model import ChimeraVowel


def main():
    a = sys.argv[1:]
    n_t, steps, restarts = (int(a[0]) if a else 13), (int(a[1]) if len(a) > 1 else 150), (int(a[2]) if len(a) > 2 else 4)
    m = ChimeraVowel("data/ref.json")
    net = load_correction()
    D = json.load(open("data/targets.json"))
    f0 = D["f0"]
    summary = {"linear": [], "corrected": []}
    for tg in D["targets"][:n_t]:
        fq_all, db_all = torch.tensor(tg["freqs"], dtype=torch.float64), torch.tensor(tg["db"], dtype=torch.float64)
        sel = fq_all <= 3500
        fq, db = fq_all[sel], db_all[sel]
        hidden = torch.tensor([(tg["artic"][k] - LO[k]) / (HI[k] - LO[k]) for k in FREE], dtype=torch.float64)
        with torch.no_grad():
            ft = peaks(m.freqs, m([to_artic(hidden)])[0])[:3]
        line = f"{tg['name']}:"
        for name, c in (("linear", None), ("corrected", net)):
            gen = torch.Generator().manual_seed(0)
            tot, data, u = fit_one(m, fq, db, f0, steps, restarts, 10.0, 5.0, gen, corr=c)
            with torch.no_grad():
                ff = peaks(m.freqs, m([to_artic(u)])[0])[:3]
                d_true = objective(m, hidden, fq, db, f0, 10.0, 5.0, hard=True, corr=c)[0].item() ** 0.5
            err = [abs((u[i] - hidden[i]).item()) * (HI[k] - LO[k]) for i, k in enumerate(FREE)]
            frel = sum(abs(x - y) / y for x, y in zip(ff, ft)) / max(len(ft), 1)
            summary[name].append((data**0.5, d_true, frel, sum(err) / len(err), err))
            line += f"  {name}: rmse {data**0.5:.2f} (truth {d_true:.2f}) formant {100*frel:.1f}% artic {sum(err)/len(err):.2f}cm |"
        print(line, flush=True)
    print("\nMEAN over", len(summary["linear"]), "targets")
    for name, rows in summary.items():
        k = len(rows)
        per = [sum(r[4][i] for r in rows) / k for i in range(len(FREE))]
        print(f"  {name:9s} harmonic rmse {sum(r[0] for r in rows)/k:.2f} dB | at truth {sum(r[1] for r in rows)/k:.2f} dB | formants {100*sum(r[2] for r in rows)/k:.1f}% | artic err {sum(r[3] for r in rows)/k:.2f} cm")
        print("            per-articulator (cm):", {kk: round(v, 2) for kk, v in zip(FREE, per)})


if __name__ == "__main__":
    main()
