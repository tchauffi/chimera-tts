"""Measure how the fixed airway scales with the body's scale k, from the engine's dumps (exporter: chimera-export ...
scale=K builds the male body scaled by K at 96/K kHz, so the node counts are the male's).

usage: python scripts/body_scaling.py      (needs data/ref_body_{male,scale0.8,scale0.74,scale0.9,scale1.05}.json)
Writes data/body_scaling.json: per node / per branch exponents of area, dx, port area, port length, slit, extra R.
Tract nodes (36 sections, set from geometry) get exponent 0 here. Checks the exponents on the other scales.
"""
import json

import numpy as np

KEYS = {"area": ("area_target", "node"), "dx": ("dx_target", "node"), "port_area": ("port_area_target", "branch"),
        "port_len": ("port_len", "branch"), "port_slit": ("port_slit", "branch"), "port_extra_r": ("port_extra_r", "branch")}


def main():
    base = json.load(open("data/ref_body_male.json"))
    ref = json.load(open("data/ref_body_scale0.8.json"))
    m = base["meta"]
    tract = set(range(m["ph_first"], m["ph_first"] + m["n_ph"])) | set(range(m["or_first"], m["or_first"] + m["n_or"]))
    out = {}
    for name, (key, kind) in KEYS.items():
        x = np.array(base["samples"][0]["inputs"][key], float); y = np.array(ref["samples"][0]["inputs"][key], float)
        e = np.zeros_like(x)
        nz = (np.abs(x) > 1e-12) & (np.abs(y) > 1e-12)
        e[nz] = np.round(np.log(y[nz] / x[nz]) / np.log(0.8), 6)
        if kind == "node":
            e[list(tract)] = 0.0
        out[name] = e.tolist()
    for k, f in [(0.74, "scale0.74"), (0.9, "scale0.9"), (1.05, "scale1.05")]:
        d = json.load(open(f"data/ref_body_{f}.json"))
        worst = 0.0
        for name, (key, kind) in KEYS.items():
            x = np.array(base["samples"][0]["inputs"][key], float); y = np.array(d["samples"][0]["inputs"][key], float)
            pred = x * k ** np.array(out[name])
            idx = [i for i in range(len(x)) if not (kind == "node" and i in tract)]
            worst = max(worst, float(np.max(np.abs(pred[idx] - y[idx]) / (np.abs(y[idx]) + 1e-9))))
        print(f"  scale {k}: worst relative error of the power laws over all fixed-airway quantities {worst:.2e}")
    json.dump(out, open("data/body_scaling.json", "w"))
    print("exponents:", {n: sorted(set(v)) for n, v in out.items()}, "-> data/body_scaling.json")


if __name__ == "__main__":
    main()
