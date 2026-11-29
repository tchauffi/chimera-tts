"""Recover articulators from a target |H(f)| (dB) by gradient descent, starting from neutral.

Self-consistent test: the target is rendered by the (Rust-verified) torch model from hidden
articulator values, so any residual is optimisation / identifiability, not model mismatch.
"""
import json
import time

import torch

from diff_chimera.model import ChimeraVowel
from diff_chimera.tract import NEUTRAL

FREE = ["jaw", "tb_x", "tb_y", "lip_ap", "lip_prot", "root", "larynx"]
LO = dict(jaw=0.0, tb_x=1.8, tb_y=5.8, lip_ap=0.2, lip_prot=0.0, root=-0.8, larynx=-0.5)
HI = dict(jaw=2.0, tb_x=4.2, tb_y=8.0, lip_ap=1.8, lip_prot=1.2, root=0.8, larynx=0.5)


def peaks(freqs, mag, min_f=150.0):
    db = 20 * torch.log10(mag)
    return [freqs[i].item() for i in range(1, len(db) - 1)
            if freqs[i] >= min_f and db[i] > db[i - 1] and db[i] >= db[i + 1]]


def main(n_targets=6, steps=400):
    m = ChimeraVowel("data/ref.json")
    S = json.load(open("data/ref.json"))["samples"]
    band = (m.freqs >= 60) & (m.freqs <= 5000)
    res = []
    for t in range(n_targets):
        hidden = {k: S[t]["artic"][k] for k in FREE}
        with torch.no_grad():
            target_db = 20 * torch.log10(m([{**NEUTRAL, **hidden}])[0])
        z = torch.zeros(len(FREE), dtype=torch.float64)
        for i, k in enumerate(FREE):
            u = min(max((NEUTRAL[k] - LO[k]) / (HI[k] - LO[k]), 0.02), 0.98)
            z[i] = torch.log(torch.tensor(u / (1 - u)))
        z.requires_grad_()
        opt = torch.optim.Adam([z], lr=0.05)

        def artic():
            u = torch.sigmoid(z)
            return {**NEUTRAL, **{k: LO[k] + (HI[k] - LO[k]) * u[i] for i, k in enumerate(FREE)}}

        t0 = time.time()
        for _ in range(steps):
            opt.zero_grad()
            pred_db = 20 * torch.log10(m([artic()], hard=False)[0])
            loss = ((pred_db - target_db)[band] ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            a = artic()
            pred = m([a])[0]
            rmse = ((20 * torch.log10(pred) - target_db)[band] ** 2).mean().sqrt().item()
            ft, fp = peaks(m.freqs, 10 ** (target_db / 20))[:3], peaks(m.freqs, pred)[:3]
        err = {k: round(abs(a[k].item() - hidden[k]), 3) for k in FREE}
        print(f"target {t}: rmse {rmse:.2f} dB ({time.time() - t0:.0f}s)")
        print("   formants true", [round(x) for x in ft], "fit", [round(x) for x in fp])
        print("   |artic err|", err)
        res.append(rmse)
    print("mean rmse dB", sum(res) / len(res))


if __name__ == "__main__":
    main()
