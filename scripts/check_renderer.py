"""Sanity checks of the differentiable renderer against the engine's dump (teacher forcing).

usage: python scripts/check_renderer.py [n_utterances]
1. ArticDynamics(commanded blend) vs the engine's realized articulators.
2. Render from the engine's own areas + source state vs the FDTD audio: level and log-mel distance.
"""
import glob
import json
import sys

import numpy as np
import torch

from diff_chimera.geomnet import ENGINE_NAMES
from diff_chimera.renderer import CM_H2O, CTRL_HZ, Renderer, mel_fn

COLS = json.load(open("data/ds/columns.json"))
IX = {c: i for i, c in enumerate(COLS)}


def load_utts(n, split="train", ds="data/ds"):
    man = {j["name"]: j for j in map(json.loads, open(f"{ds}/manifest.jsonl"))}
    out = []
    for f in sorted(glob.glob(f"{ds}/shard_*.npz")):
        z = np.load(f)
        names = z["names"]
        if not any(man[str(n)]["split"] == split for n in names): continue
        fr_all, f_off, au_all, a_off = z["frames"], z["frame_off"], z["audio"], z["audio_off"]  # each z[...] re-reads: load once
        for k, name in enumerate(names):
            if man[str(name)]["split"] != split: continue
            fr = fr_all[f_off[k]:f_off[k + 1]].copy()
            au = au_all[a_off[k]:a_off[k + 1]].astype(np.float32)
            out.append((str(name), fr, au, man[str(name)]))
            if len(out) >= n: return out
    return out


def tracks(fr, dev="cuda"):
    T = lambda cols: torch.tensor(fr[:, [IX[c] for c in cols]], dtype=torch.float32, device=dev)
    return dict(
        val=T([f"cmd_{n}" for n in ENGINE_NAMES]), w=T([f"w_{n}" for n in ENGINE_NAMES]), x=T([f"x_{n}" for n in ENGINE_NAMES]),
        steps=torch.tensor(np.round(fr[:, IX["t"]] * CTRL_HZ), device=dev),
        area36=T([f"ph_area_{i}" for i in range(18)] + [f"or_area_{i}" for i in range(18)]),
        area_min=T([f"ph_min_{i}" for i in range(18)] + [f"or_min_{i}" for i in range(18)]),
        ph_len=T(["ph_len"])[:, 0], or_len=T(["or_len"])[:, 0], velum=T(["x_velum"])[:, 0],
        f0=T(["src_f0"])[:, 0], effort=T(["src_effort"])[:, 0], abduction=T(["src_abduction"])[:, 0], closure=T(["src_closure"])[:, 0],
        p_lung=(T(["src_pressure"])[:, 0] * T(["src_gate"])[:, 0] * CM_H2O))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    utts = load_utts(n)
    r = Renderer()
    mel = mel_fn()
    # 1. dynamics
    errs = []
    for name, fr, au, meta in utts:
        t = tracks(fr)
        with torch.no_grad():
            x = r.dyn(t["val"][None], t["w"][None], t["steps"].long())[0]
        errs.append((x - t["x"]).abs().mean(0).cpu().numpy())
    e = np.mean(errs, 0)
    print("articulator dynamics, mean |model - engine| per articulator (cm or units):")
    print("  " + "  ".join(f"{n}={v:.3f}" for n, v in zip(ENGINE_NAMES, e)))
    # 2. acoustics, teacher-forced on the engine's own areas and source state
    rows = []
    for name, fr, au, meta in utts:
        t = tracks(fr)
        F = len(fr)
        with torch.no_grad():
            y = r.render(dict(area36=t["area36"][None], ph_len=t["ph_len"][None], or_len=t["or_len"][None], velum=t["velum"][None]),
                         {k: t[k][None] for k in ("f0", "effort", "abduction", "closure", "p_lung")})[0]
        ref = torch.tensor(au[: F * 240], device="cuda")
        y = y[: len(ref)]
        g = (ref.std() / y.std()).item()
        d_mel = (mel(y * g) - mel(ref)).abs().mean().item()
        rows.append((name, meta["kind"], g, d_mel))
    print("\nteacher-forced render vs FDTD audio (gain matched per utterance):")
    for name, kind, g, d in rows:
        print(f"  {name} {kind:14s} level ratio FDTD/render {g:9.3g}  log-mel L1 {d:.3f}")
    print(f"mean log-mel L1 {np.mean([r[3] for r in rows]):.3f} | level ratio spread (log10 sd) {np.std(np.log10([r[2] for r in rows])):.2f}")


if __name__ == "__main__":
    main()
