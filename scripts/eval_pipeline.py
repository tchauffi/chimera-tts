"""Fidelity of the torch pipeline against the FDTD engine, stage by stage (held-out val utterances of data/ds).

usage: python scripts/eval_pipeline.py [n_utterances]
  A: engine areas + engine source state (teacher forcing; what calibration saw)
  B: engine realized articulators -> GeomNet geometry, engine source state
  C: commanded control tracks -> ArticDynamics + SourceDynamics -> GeomNet -> renderer (the full differentiable chain)
Reports log-mel L1 against the FDTD audio (lower = closer).
"""
import sys

import numpy as np
import torch

from check_renderer import IX, load_utts, tracks
from diff_chimera.geomnet import ENGINE_NAMES, load_geomnet
from diff_chimera.planner import CONTROL_NAMES
from diff_chimera.renderer import Pipeline, Renderer, load_calibration, mel_fn

DEV = "cuda"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    utts = load_utts(n, "val")
    r = load_calibration(Renderer(geomnet=load_geomnet()))
    pipe = Pipeline(r)
    mel = mel_fn()
    res = {"A engine areas + source": [], "B GeomNet(engine articulators)": [], "C full chain from commands": []}
    for name, fr, au, meta in utts:
        t = tracks(fr); F = len(fr)
        ref = torch.tensor(au[: F * 240], device=DEV)
        src = {k: t[k][None] for k in ("f0", "effort", "abduction", "closure", "p_lung")}
        with torch.no_grad():
            yA = r.render(dict(area36=t["area36"][None], ph_len=t["ph_len"][None], or_len=t["or_len"][None], velum=t["velum"][None], area_min=t["area_min"][None]), src)[0]
            yB = r.render(r.geometry(t["x"][None]), src)[0]
            V = torch.tensor(fr[:, [IX[f"cmd_{c}"] for c in CONTROL_NAMES]], device=DEV)[None]
            W = torch.tensor(fr[:, [IX[f"w_{c}"] for c in CONTROL_NAMES]], device=DEV)[None]
            T = torch.tensor(fr[:, IX["t"]], device=DEV)
            yC = pipe(V, W, T, torch.tensor([meta["params"].get("f0", 110.0)], device=DEV))[0][0]
        for k, y in zip(res, (yA, yB, yC)):
            res[k].append((mel(y[: len(ref)]) - mel(ref)).abs().mean().item())
    for k, v in res.items():
        print(f"  {k:34s} log-mel L1 vs FDTD {np.mean(v):.3f}")


if __name__ == "__main__":
    main()
