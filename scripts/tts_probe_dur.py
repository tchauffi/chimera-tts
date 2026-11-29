"""Duration-constrained variant of tts_probe.py. Objective = Whisper NLL + lam * max(0, mean duration ratio - cap), where the
ratio is audio length against the engine defaults' (so stretching speech is no longer free).

Headroom probe: black-box (CMA-ES) search over the planner's settings, scored by Whisper's likelihood of the text.

usage: python scripts/tts_probe_dur.py [generations] [popsize] [n_dev] [lam] [cap]
Parameters (26): rate, vowel/consonant duration scales, pitch accent, f0, nasal-vowel port, and per vowel group
(front-rounded y ø œ; open a ɑ ɛ ɔ; close i e u o; schwa ə) offsets in cm for tbX, tbY, jaw, lipAp, lipProt.
Dev sentences drive the search; the 40 held-out test sentences (same as the ablations) are scored with WER by
Whisper small (the judge we optimise against) and Whisper base (a second judge).
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cma
import librosa
import numpy as np
from faster_whisper import WhisperModel

from tts_baseline import sentences, to_ipa, wer
from gpu_nll import GpuNll

SPEAK = "./exporter/target/release/speak"
GROUPS = {"front_rounded": ["y", "ø", "œ"], "open": ["a", "ɑ", "ɛ", "ɔ"], "close": ["i", "e", "u", "o"], "schwa": ["ə"]}
ARTS = ["tbX", "tbY", "jaw", "lipAp", "lipProt"]
NAMES = ["rate", "vowel_scale", "cons_scale", "accent", "f0", "nasal_port"] + [f"{g}.{a}" for g in GROUPS for a in ARTS]
D = len(NAMES)


def to_params(z):
    z = np.asarray(z, dtype=float)
    p = dict(rate=float(np.clip(np.exp(0.35 * z[0]), 0.45, 1.3)), vowel_scale=float(np.clip(1 + 0.4 * z[1], 0.7, 2.0)),
             cons_scale=float(np.clip(1 + 0.25 * z[2], 0.6, 1.4)), accent=float(np.clip(0.14 + 0.08 * z[3], 0.0, 0.4)),
             f0=float(np.clip(110 + 12 * z[4], 90, 150)), nasal_port=float(np.clip(0.3 + 0.2 * z[5], 0.1, 1.0)), deltas={})
    k = 6
    for g, vowels in GROUPS.items():
        d = {a: float(np.clip(0.35 * z[k + i], -1.2, 1.2)) for i, a in enumerate(ARTS)}
        k += len(ARTS)
        for v in vowels:
            p["deltas"][v] = d
    return p


G = {}


def _init(model_name):
    G["asr"] = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=1, num_workers=1)


def _render(ipa, params_path):
    out = f"{OUT}/tmp_{os.getpid()}.f32"
    subprocess.run([SPEAK, ipa, out, "--params", params_path], check=True, capture_output=True)
    y = librosa.resample(np.fromfile(out, dtype="<f4"), orig_sr=48000, target_sr=16000)
    return y


def render_only(args):
    ipa, params_path = args
    return _render(ipa, params_path).astype(np.float32)


def job_wer(args):
    ipa, ref, params_path = args
    y = _render(ipa, params_path)
    hyp = " ".join(s.text for s in G["asr"].transcribe(y, language="fr", beam_size=1)[0])
    return (*wer(ref, hyp), len(y) / 16000)


OUT = "data/probe_dur"


def write(p, name):
    path = f"{OUT}/{name}.json"
    json.dump(p, open(path, "w")); return path


def main():
    gens = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    pop = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    n_dev = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    lam = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    cap = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    os.makedirs(OUT, exist_ok=True)
    allitems = sentences("fr", 40 + n_dev)
    test, dev = allitems[:40], allitems[40:]
    dev_ipa = [(to_ipa(it[0], "fr"), it[0]) for it in dev]
    test_ipa = [(to_ipa(it[0], "fr"), it[0]) for it in test]
    workers = min(14, os.cpu_count() or 8)
    t0 = time.time()
    scorer = GpuNll()
    refs = [r for _, r in dev_ipa]
    es = cma.CMAEvolutionStrategy(np.zeros(D), 0.5, dict(popsize=pop, seed=1, verbose=-9))
    best = (1e9, None)
    with ProcessPoolExecutor(workers) as ex:
        base_path = write(to_params(np.zeros(D)), "base")
        base_audios = list(ex.map(render_only, [(i, base_path) for i, _ in dev_ipa]))
        base_len = np.array([len(x) for x in base_audios], dtype=float)
        base_nll = float(np.mean(scorer(base_audios, refs)))
        print(f"dev NLL/token at the engine's defaults: {base_nll:.3f}  (penalty {lam} x max(0, duration ratio - {cap}))", flush=True)
        for g in range(gens):
            cands = es.ask()
            paths = [write(to_params(z), f"c{i}") for i, z in enumerate(cands)]
            audios = list(ex.map(render_only, [(i, p) for p in paths for i, _ in dev_ipa], chunksize=4))
            nlls = np.array(scorer(audios, refs * len(paths))).reshape(len(paths), len(dev_ipa)).mean(1)
            lens = np.array([len(x) for x in audios], dtype=float).reshape(len(paths), len(dev_ipa))
            ratio = (lens / base_len[None]).mean(1)
            vals = nlls + lam * np.maximum(0.0, ratio - cap)
            es.tell(cands, list(vals))
            j = int(np.argmin(vals))
            if vals[j] < best[0]:
                best = (float(vals[j]), np.array(cands[j]), float(nlls[j]), float(ratio[j]))
            print(f"gen {g:2d}: best objective {vals.min():.3f} (NLL {nlls[j]:.3f}, duration x{ratio[j]:.2f})  mean obj {vals.mean():.3f}  best so far {best[0]:.3f} (NLL {best[2]:.3f}, x{best[3]:.2f})  ({time.time() - t0:.0f}s)", flush=True)
    zbest = best[1]
    json.dump(dict(z=zbest.tolist(), names=NAMES, params=to_params(zbest), objective=best[0], dev_nll=best[2], dev_duration_ratio=best[3], base_dev_nll=float(base_nll), lam=lam, cap=cap), open(f"{OUT}/best.json", "w"), indent=1)
    print("\nbest parameters (changes from the engine's defaults):")
    pp = to_params(zbest)
    print({k: round(v, 2) for k, v in pp.items() if k != "deltas"})
    for g, vs in GROUPS.items():
        print(f"  {g:14s}", {a: round(v, 2) for a, v in pp["deltas"][vs[0]].items()})

    # held-out evaluation with two judges
    unconstrained = json.load(open("data/probe/best.json"))["params"]
    settings = {"engine defaults": to_params(np.zeros(D)), "rate 0.85": dict(rate=0.85), "uniform slowdown (rate 0.65)": dict(rate=0.65),
                "unconstrained optimum": unconstrained, "duration-constrained optimum": pp}
    for judge in ("small", "base"):
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(judge,)) as ex:
            res = {}
            for name, p in settings.items():
                path = write(p, "eval_" + name.split()[0] + name.split()[-1])
                res[name] = list(ex.map(job_wer, [(i, r, path) for i, r in test_ipa]))
                e, k = sum(x[0] for x in res[name]), sum(x[1] for x in res[name])
                print(f"[judge whisper-{judge}] held-out WER, {name:30s} {100 * e / k:5.1f}%  ({e}/{k})", flush=True)
            base = np.array([x[0] for x in res["engine defaults"]]); base_s = np.array([x[2] for x in res["engine defaults"]])
            for name in list(settings)[1:]:
                d = np.array([x[0] for x in res[name]]) - base
                dur = np.mean(np.array([x[2] for x in res[name]]) / base_s)
                print(f"    {name:30s} vs defaults: {d.mean():+.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f} errors/sentence | duration x{dur:.2f}")
            if judge == "small":
                a1 = np.array([x[0] for x in res["duration-constrained optimum"]]); a0 = np.array([x[0] for x in res["engine defaults"]])
                for ref in ("rate 0.85", "uniform slowdown (rate 0.65)"):
                    d = a1 - np.array([x[0] for x in res[ref]])
                    print(f"    constrained optimum vs {ref}: {d.mean():+.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f} errors/sentence")


if __name__ == "__main__":
    main()
