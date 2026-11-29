"""Check the body-scaled fixed airway in torch against the engine's transfer functions.

usage: python scripts/check_body_transfer.py
(a) scaled male bodies (data/ref_body_scale*.json, built at 96/k kHz: male node counts): torch with the male dump's
    airway scaled by k (geomnet.assemble + body.scale_static) on the dump's own areas -> |H| vs the engine's, in dB.
    Should match to round-off.
(b) the presets (data/ref_body_{female,child}.json, the engine as it runs at 96 kHz, with fewer tract sections): torch's
    fixed 18 + 18 grid (exact geometry from exporter geom_body) -> |H| vs the engine's. Measures the grid difference.
"""
import json
import subprocess

import numpy as np
import torch

from diff_chimera.body import PRESETS, scale_static
from diff_chimera.elements import linear_elements
from diff_chimera.geomnet import ENGINE_NAMES, assemble
from diff_chimera.model import ChimeraVowel
from diff_chimera.transfer import transfer_function

ART_JSON = ["jaw", "tb_x", "tb_y", "tt_x", "tt_y", "tt_curl", "root", "lip_ap", "lip_prot", "lip_width", "labiodental", "velum",
            "larynx", "epilarynx", "ventricular", "lateral", "dorsum"]
TMP = "/tmp/claude-1000/-home-tchauffi-diff-chimera/ec258a19-f4c8-4929-a6b2-c4e00ffdb461/scratchpad"


def torch_mag(m, area36, ph_len, or_len, velum, k, freqs):
    a, dx, p = assemble(m, area36, ph_len, or_len, velum, scale=k)
    el = linear_elements(scale_static(m.static, k), a, dx, p, hard=True)
    return transfer_function(m.topo, el["l"], el["r"], el["gate"], el["c"], el["wall_area"], el["rad_area"], freqs)


def db(x):
    return 20 * np.log10(np.maximum(np.asarray(x, float), 1e-12))


def main():
    m = ChimeraVowel("data/ref.json")
    for name in ("scale0.74", "scale0.8", "scale0.9", "scale1.05", "male"):
        d = json.load(open(f"data/ref_body_{name}.json")); S = d["samples"]; k = d["meta"]["scale"]
        area36 = torch.tensor([s["ph_areas"] + s["or_areas"] for s in S], dtype=torch.float64)
        ph, orl = torch.tensor([s["ph_len"] for s in S], dtype=torch.float64), torch.tensor([s["or_len"] for s in S], dtype=torch.float64)
        vel = torch.tensor([s["artic"]["velum"] for s in S], dtype=torch.float64)
        mag = torch_mag(m, area36, ph, orl, vel, torch.full((len(S),), k, dtype=torch.float64), torch.tensor(d["freqs"], dtype=torch.float64))
        err = np.abs(db(mag.numpy()) - db([s["mag"] for s in S]))
        print(f"(a) {name:10s} k={k:.2f}: |H| torch vs engine (same node counts) max {err.max():.2e} dB, mean {err.mean():.2e} dB", flush=True)
    for name in ("female", "child"):
        d = json.load(open(f"data/ref_body_{name}.json")); S = d["samples"]; b = PRESETS[name]
        X = np.array([[s["artic"][a] for a in ART_JSON] + [b["scale"], b["pharynx"], b["tongue_radius"], b["lip_width"]] for s in S], np.float32)
        X.tofile(f"{TMP}/xb.f32"); subprocess.run(["exporter/target/release/geom_body", f"{TMP}/xb.f32", f"{TMP}/gb.f32"], check=True)
        g = torch.tensor(np.fromfile(f"{TMP}/gb.f32", np.float32).reshape(len(S), 75), dtype=torch.float64)
        vel = torch.tensor([s["artic"]["velum"] for s in S], dtype=torch.float64)
        mag = torch_mag(m, g[:, :36], g[:, 72], g[:, 73], vel, torch.full((len(S),), b["scale"], dtype=torch.float64), torch.tensor(d["freqs"], dtype=torch.float64))
        err = np.abs(db(mag.numpy()) - db([s["mag"] for s in S]))
        per = err.mean(1)
        print(f"(b) {name:7s}: torch 18+18 grid vs engine's {d['meta']['n_ph']}+{d['meta']['n_or']} sections: mean {err.mean():.2f} dB, median per posture "
              f"{np.median(per):.2f} dB, 95th pct {np.percentile(per, 95):.2f} dB", flush=True)
        # the same comparison for the male body is exact (same grid): reference point
    assert ENGINE_NAMES  # (import kept for the articulator order documentation)


if __name__ == "__main__":
    main()
