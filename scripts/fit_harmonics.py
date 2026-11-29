"""Fit articulators (+ source gain/tilt) to harmonic amplitudes of a rendered vowel.

Per target: restarts (neutral + random inits), optional priors (L2 toward neutral, smooth
area function). Gain and tilt are solved in closed form at every step.
usage: python scripts/fit_harmonics.py [n_targets] [steps] [restarts] [lam_prior] [lam_smooth]
"""
import json
import sys
import time

import torch

from diff_chimera.model import ChimeraVowel

from diff_chimera.fitting import FREE, HI, LO, U_NEUTRAL, fit_one, objective, peaks, to_artic  # noqa: E402,F401


def main():
    a = sys.argv[1:]
    n_t, steps, restarts = int(a[0]) if a else 5, int(a[1]) if len(a) > 1 else 200, int(a[2]) if len(a) > 2 else 4
    lam_p, lam_s = (float(a[3]) if len(a) > 3 else 10.0), (float(a[4]) if len(a) > 4 else 5.0)
    m = ChimeraVowel("data/ref.json")
    D = json.load(open("data/targets.json"))
    f0 = D["f0"]
    gen = torch.Generator().manual_seed(0)
    print(f"steps={steps} restarts={restarts} lam_prior={lam_p} lam_smooth={lam_s}")
    rows = []
    for tg in D["targets"][:n_t]:
        fq = torch.tensor(tg["freqs"], dtype=torch.float64)
        db = torch.tensor(tg["db"], dtype=torch.float64)
        hidden = torch.tensor([(tg["artic"][k] - LO[k]) / (HI[k] - LO[k]) for k in FREE], dtype=torch.float64)
        with torch.no_grad():
            d_true, _ = objective(m, hidden, fq, db, f0, lam_p, lam_s, hard=True)
        t0 = time.time()
        tot, data, u = fit_one(m, fq, db, f0, steps, restarts, lam_p, lam_s, gen)
        with torch.no_grad():
            ft = peaks(m.freqs, m([to_artic(hidden)])[0])[:3]
            ff = peaks(m.freqs, m([to_artic(u)])[0])[:3]
        err = {k: round(abs((u[i] - hidden[i]).item()) * (HI[k] - LO[k]), 2) for i, k in enumerate(FREE)}
        rel = [abs(x - y) / y for x, y in zip(ff, ft)]
        print(f"{tg['name']}: harmonic rmse fit {data**0.5:.2f} dB (at true artic {d_true.item()**0.5:.2f}); "
              f"F1-3 true {[round(x) for x in ft]} fit {[round(x) for x in ff]}  ({time.time()-t0:.0f}s)")
        print("   |artic err| (cm)", err)
        rows.append((data**0.5, sum(rel) / max(len(rel), 1), sum(err.values()) / len(err)))
    k = len(rows)
    print(f"MEAN over {k}: rmse {sum(r[0] for r in rows)/k:.2f} dB, formant rel err {100*sum(r[1] for r in rows)/k:.1f}%, mean |artic err| {sum(r[2] for r in rows)/k:.2f}")


if __name__ == "__main__":
    main()
