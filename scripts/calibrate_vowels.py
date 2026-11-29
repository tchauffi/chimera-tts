"""Calibrate French vowel targets from data: per vowel, the one posture whose predicted harmonic envelope best fits all tokens.

usage: python scripts/calibrate_vowels.py [tokens.json] [out.json]
Start: the engine's own target for that vowel (non-fitted articulators -- lip width, tongue tip, curl -- stay at the engine's values).
Loss: Huber on each token's dB error (gain+tilt removed per token, learned correction net on), plus a weak prior to the engine's target.
Tokens split by utterance: 80% fit, 20% held out for reporting. Nasal vowels get their own fit with the velum free.
Writes the calibrated targets and, for `speak --params`, per-vowel offsets from the engine's targets.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from diff_chimera.correction import load_correction, profiled_residual
from diff_chimera.elements import linear_elements
from diff_chimera.fitting import FREE, HI, LO, peaks
from diff_chimera.model import ChimeraVowel
from diff_chimera.tract import NEUTRAL
from diff_chimera.transfer import transfer_function

CAL_LO = dict(jaw=-0.2, tb_x=1.0, tb_y=5.0, lip_ap=-0.5, lip_prot=-0.2, root=-1.5, larynx=-1.0, velum=-0.15)
CAL_HI = dict(jaw=3.0, tb_x=4.8, tb_y=8.5, lip_ap=2.5, lip_prot=1.6, root=1.5, larynx=1.0, velum=1.2)
ENG = dict(jaw="jaw", tb_x="tbX", tb_y="tbY", lip_ap="lipAp", lip_prot="lipProt", root="root", larynx="larynx")
H = 40
G = {}


def _init():
    torch.set_num_threads(1)
    G["m"], G["corr"] = ChimeraVowel("data/ref.json"), load_correction()
    G["table"] = json.load(open("third_party/chimera-vocal-synth/crates/chimera/src/phonetics/vowelTargets.generated.json"))["male"]


def tok_arrays(toks):
    B = len(toks)
    fq = torch.full((B, H), 100.0, dtype=torch.float64); db = torch.zeros(B, H, dtype=torch.float64); mk = torch.zeros(B, H, dtype=torch.float64)
    for i, t in enumerate(toks):
        n = min(len(t["fq"]), H); fq[i, :n] = torch.tensor(t["fq"][:n]); db[i, :n] = torch.tensor(t["db"][:n]); mk[i, :n] = 1.0
    return fq, db, mk, torch.tensor([t["f0"] for t in toks], dtype=torch.float64)


def token_rms(vals, ctx, tk, hard):
    """Per-token dB error of the vowel posture `vals` (dict name -> tensor) against the tokens tk=(fq,db,mask,f0)."""
    m, corr = G["m"], G["corr"]
    fq, db, mk, f0 = tk
    B = f0.shape[0]
    area, dx, port = m.network_inputs({**ctx, **vals})
    el = linear_elements(m.static, area[None], dx[None], port[None], hard=hard)
    ex = lambda t: t.expand(B, *t.shape[1:])
    mag = transfer_function(m.topo, ex(el["l"]), ex(el["r"]), ex(el["gate"]), ex(el["c"]), ex(el["wall_area"]), ex(el["rad_area"]), fq)
    base = 20 * torch.log10(mag * 2 * np.pi * fq)
    u = torch.stack([(vals[k] - LO[k]) / (HI[k] - LO[k]) for k in FREE]).clamp(-0.3, 1.3)
    base = base + corr(u[None].expand(B, -1), f0, fq, base, mk)
    res = profiled_residual(db, base, fq, f0, mk)
    return torch.sqrt((res**2).sum(1) / mk.sum(1) + 1e-6)


def calibrate(job):
    key, toks_fit, toks_held, nasal = job
    table = G["table"]; vowel = key.replace("̃", "")
    e = table[vowel]["artic"]
    ctx = {**NEUTRAL, "tt_x": e["ttX"], "tt_y": e["ttY"], "tt_curl": e["ttCurl"], "lip_width": e["lipWidth"]}
    x0 = {k: float(e[ENG[k]]) for k in ENG}; x0["velum"] = 0.3 if nasal else -0.15
    free = [k for k in FREE if k != "velum" or nasal]
    ctx = {**ctx, **{k: x0[k] for k in FREE}}
    tk_fit, tk_held = tok_arrays(toks_fit), tok_arrays(toks_held)
    T = lambda d: {k: torch.tensor(v, dtype=torch.float64) for k, v in d.items()}

    def run(start, steps=200):
        zs = {k: torch.logit(torch.tensor((start[k] - CAL_LO[k]) / (CAL_HI[k] - CAL_LO[k])).clamp(0.02, 0.98).double()).clone().requires_grad_() for k in free}
        opt = torch.optim.Adam(list(zs.values()), lr=0.04)
        val = lambda: {**{k: torch.tensor(float(ctx[k]), dtype=torch.float64) for k in FREE}, **{k: CAL_LO[k] + (CAL_HI[k] - CAL_LO[k]) * torch.sigmoid(z) for k, z in zs.items()}}
        for _ in range(steps):
            opt.zero_grad()
            v = val()
            rms = token_rms(v, ctx, tk_fit, hard=False)
            hub = torch.where(rms < 6.0, 0.5 * rms**2, 6.0 * (rms - 3.0)).mean()
            prior = 0.3 * torch.stack([((v[k] - x0[k]) / 0.6) ** 2 for k in free]).mean()
            (hub + prior).backward(); opt.step()
        with torch.no_grad():
            v = val(); loss = token_rms(v, ctx, tk_fit, hard=True).mean().item()
        return loss, {k: float(v[k]) for k in FREE}

    rng = np.random.default_rng(0)
    runs = [run(x0)]
    for _ in range(2):  # perturbed starts: how well-determined is the answer?
        s = {k: float(np.clip(x0[k] + rng.normal(0, 0.4), CAL_LO[k] + 0.05, CAL_HI[k] - 0.05)) for k in free}
        runs.append(run({**x0, **s}))
    runs.sort(key=lambda r: r[0])
    best = runs[0][1]
    with torch.no_grad():
        ev = {k: float(token_rms({k2: torch.tensor(x0[k2], dtype=torch.float64) for k2 in FREE}, ctx, tk_held, True).mean()) if k == "engine" else
              float(token_rms({k2: torch.tensor(best[k2], dtype=torch.float64) for k2 in FREE}, ctx, tk_held, True).mean()) for k in ("engine", "calibrated")}
        fm = lambda d: [round(x) for x in peaks(G["m"].freqs, G["m"]([{**ctx, **{k: float(d[k]) for k in FREE}}])[0])[:3]]
        formants = dict(engine=fm(x0), calibrated=fm(best))
    spread = {k: float(np.std([r[1][k] for r in runs])) for k in free}
    return key, dict(n_fit=len(toks_fit), n_held=len(toks_held), engine=x0, calibrated=best, heldout_rmse=ev, formants=formants,
                     fit_rmse_runs=[r[0] for r in runs], start_spread=spread)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/vowel_tokens_fr.json"
    dst = sys.argv[2] if len(sys.argv) > 2 else "data/vowel_calibration_fr.json"
    toks = json.load(open(src))
    groups = {}
    for t in toks:
        groups.setdefault(t["vowel"] + ("̃" if t["nasal"] else ""), []).append(t)
    rng = np.random.default_rng(0)
    jobs = []
    for key, ts in groups.items():
        if len(ts) < 80: continue
        held = [t for t in ts if int(hashlib.md5(t["utt"].encode()).hexdigest(), 16) % 5 == 0]
        fit = [t for t in ts if t not in held]
        if len(fit) > 500: fit = [fit[i] for i in rng.choice(len(fit), 500, replace=False)]
        if len(held) > 300: held = [held[i] for i in rng.choice(len(held), 300, replace=False)]
        jobs.append((key, fit, held, "̃" in key))
    t0 = time.time()
    with ProcessPoolExecutor(min(14, len(jobs)), initializer=_init) as ex:
        res = dict(ex.map(calibrate, sorted(jobs, key=lambda j: -len(j[1]))))
    json.dump(res, open(dst, "w"), ensure_ascii=False, indent=1)
    print(f"{len(res)} vowels calibrated in {time.time() - t0:.0f}s -> {dst}\n")
    print(f"{'vowel':6s}{'tokens':>8s} {'held-out dB: engine -> calibrated':>36s}   largest changes (cm)")
    for k, r in sorted(res.items(), key=lambda kv: -kv[1]["n_fit"]):
        d = {n: r["calibrated"][n] - r["engine"][n] for n in FREE if n != "velum" or "̃" in k}
        top = sorted(d.items(), key=lambda kv: -abs(kv[1]))[:3]
        print(f"{k:6s}{r['n_fit'] + r['n_held']:8d} {r['heldout_rmse']['engine']:14.2f} -> {r['heldout_rmse']['calibrated']:5.2f}   " + "  ".join(f"{n} {v:+.2f}" for n, v in top))


if __name__ == "__main__":
    main()
