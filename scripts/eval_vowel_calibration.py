"""Do the calibrated French vowel targets improve intelligibility at the engine's default timing? (held-out WER, two judges)

usage: python scripts/eval_vowel_calibration.py
Variants: engine defaults; full calibrated offsets; shape-only (no root/larynx: those may absorb a global tract-size
mismatch); half-strength offsets. All at default timing, so any gain is from vowel quality, not slowing down.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import tts_probe_dur as P
from diff_chimera.fitting import FREE
from tts_baseline import sentences, to_ipa

ENG_KEYS = dict(jaw="jaw", tb_x="tbX", tb_y="tbY", lip_ap="lipAp", lip_prot="lipProt", root="root", larynx="larynx")


def make_params(cal, keys, strength=1.0, nasal_port=True):
    deltas = {}
    for vowel, r in cal.items():
        deltas[vowel] = {ENG_KEYS[k]: round(strength * (r["calibrated"][k] - r["engine"][k]), 4) for k in keys}
    p = dict(deltas=deltas)
    if nasal_port:
        vel = [r["calibrated"]["velum"] for v, r in cal.items() if "̃" in v]
        p["nasal_port"] = float(np.clip(np.mean(vel), 0.1, 1.0))
    return p


def main():
    P.OUT = "data/vowel_cal"; os.makedirs(P.OUT, exist_ok=True)
    cal = json.load(open("data/vowel_calibration_fr.json"))
    allk = list(ENG_KEYS); shape = ["tb_x", "tb_y", "jaw", "lip_ap", "lip_prot"]
    settings = {"engine defaults": {}, "calibrated (all 7 offsets)": make_params(cal, allk), "calibrated, shape only": make_params(cal, shape),
                "calibrated, half strength": make_params(cal, allk, 0.5)}
    print("nasal port from the calibration:", round(settings["calibrated (all 7 offsets)"]["nasal_port"], 2), "cm2 (engine default 0.30)")
    test = [(to_ipa(it[0], "fr"), it[0]) for it in sentences("fr", 40)]
    for judge in ("small", "base"):
        with ProcessPoolExecutor(14, initializer=P._init, initargs=(judge,)) as ex:
            res = {}
            for name, p in settings.items():
                path = P.write(p, "v_" + name.split()[0] + str(len(name)))
                res[name] = list(ex.map(P.job_wer, [(i, r, path) for i, r in test]))
                e, k = sum(x[0] for x in res[name]), sum(x[1] for x in res[name])
                print(f"[judge whisper-{judge}] held-out WER, {name:30s} {100 * e / k:5.1f}%  ({e}/{k})", flush=True)
            base = np.array([x[0] for x in res["engine defaults"]]); base_s = np.array([x[2] for x in res["engine defaults"]])
            for name in list(settings)[1:]:
                d = np.array([x[0] for x in res[name]]) - base
                print(f"    {name:30s} vs defaults: {d.mean():+.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f} errors/sentence | duration x{np.mean(np.array([x[2] for x in res[name]]) / base_s):.2f}")


if __name__ == "__main__":
    main()
