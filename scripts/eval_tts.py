"""End-to-end evaluation on the 40 held-out French sentences: intelligibility (Whisper WER, two judges), realism (WavLM
Frechet distance / classifier score vs real MLS speech) and audio examples.

usage: python scripts/eval_tts.py [planner checkpoints...]   (default: data/planner.pt data/planner_stageB_v1.pt)
Conditions:
  engine (FDTD)           rule-based planner + the Rust FDTD voice (the baseline of the earlier experiments)
  torch / rule tracks     the same plans' commanded tracks through the differentiable pipeline
  torch / <checkpoint>    a neural planner (its own predicted durations) through the differentiable pipeline
Writes data/eval_tts/ (wav per condition and sentence, results.json).
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

from diff_chimera.geomnet import load_geomnet
from diff_chimera.planner import CONTROL_NAMES, KINDS, Planner
from diff_chimera.renderer import Pipeline, Renderer, load_calibration
from tts_baseline import sentences, to_ipa, wer

DEV = "cuda"
OUT = os.environ.get("EVAL_OUT", "data/eval_tts")
NO_BASE = os.environ.get("NO_BASE") == "1"   # skip the engine and rule-track conditions (when adding a checkpoint)
PAUSE = "‖"
SEEDS = (0, 1, 2)
EXTRA = ["Salut, c'est Chimera !", "Bonjour, je suis une voix synthétique.", "Il pourrait s'agir de la dernière grande réforme."]


def plan(jobs):
    path = f"{OUT}/jobs.jsonl"
    with open(path, "w") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    out = subprocess.run(["./exporter/target/release/plan_segments", path], capture_output=True, text=True, check=True).stdout
    subprocess.run(["./exporter/target/release/dump_speech", path, f"{OUT}/dump"], check=True)
    return {json.loads(l)["name"]: json.loads(l) for l in out.splitlines()}


def seg_inputs(segs, vocab):
    tok, kinds, stress, flags = [], [], [], []
    prev = segs[0]["t0"]
    for i, s in enumerate(segs):
        if s["t0"] > prev + 1e-6:
            tok.append(PAUSE); kinds.append(KINDS.index("pause")); stress.append(0); flags.append([0, 1, 0])
        word_final = i + 1 == len(segs) or segs[i + 1].get("word") != s.get("word")
        tok.append(s["ipa"]); kinds.append(KINDS.index(s["kind"]) if s["kind"] in KINDS else KINDS.index("?"))
        stress.append(0 if s["stress"] is None else int(s["stress"]) + 1); flags.append([float(s.get("nasal", False)), float(word_final), 0.0])
        prev = s["t1"]
    T = lambda x, dt=torch.long: torch.tensor([x], dtype=dt, device=DEV)
    return dict(tok=T([vocab.get(t, 0) for t in tok]), kind=T(kinds), stress=T(stress), flags=T(flags, torch.float32),
                mask=torch.ones(1, len(tok), dtype=torch.bool, device=DEV), params=torch.zeros(1, 26, device=DEV))


def frame_times(F):
    k = torch.arange(1, F + 1, device=DEV, dtype=torch.float64)
    return (torch.ceil(7.5 * k) / 750.0).float()


def main():
    ckpts = sys.argv[1:] or ["data/planner.pt", "data/planner_stageB_v1.pt"]
    os.makedirs(f"{OUT}/dump", exist_ok=True)
    items = [it[0] for it in sentences("fr", 40)] + EXTRA
    jobs = [{"name": f"s{i:02d}", "ipa": to_ipa(t, "fr"), "params": {}} for i, t in enumerate(items)]
    plans = plan(jobs)
    cols = json.load(open(f"{OUT}/dump/columns.json")); ix = {c: i for i, c in enumerate(cols)}
    r = load_calibration(Renderer(geomnet=load_geomnet()), "data/renderer_calib_v6.pt"); pipe = Pipeline(r)
    audio = {}
    # engine and rule tracks
    for j in ([] if NO_BASE else jobs):
        n = j["name"]
        a48 = np.fromfile(f"{OUT}/dump/{n}.f32", dtype="<f4")
        audio.setdefault("engine (FDTD)", {})[n] = resample_poly(a48, 1, 2)
        fr = np.fromfile(f"{OUT}/dump/{n}.frames", dtype="<f4").reshape(-1, len(cols))
        V = torch.tensor(fr[:, [ix[f"cmd_{c}"] for c in CONTROL_NAMES]], device=DEV)[None]
        Wt = torch.tensor(fr[:, [ix[f"w_{c}"] for c in CONTROL_NAMES]], device=DEV)[None]
        for seed in SEEDS:
            torch.manual_seed(1000 * seed + int(n[1:]))
            with torch.no_grad():
                y = pipe(V, Wt, torch.tensor(fr[:, ix["t"]], device=DEV), torch.tensor([110.0], device=DEV))[0][0]
            audio.setdefault(f"torch / rule tracks #{seed}", {})[n] = y.cpu().numpy()
    # neural planners
    for ck in ckpts:
        if not os.path.exists(ck):
            print("missing", ck); continue
        c = torch.load(ck, weights_only=False)
        p = Planner(c["vocab"]).to(DEV); p.load_state_dict(c["state"]); p.eval()
        name = "torch / " + os.path.basename(ck).replace(".pt", "")
        for j in jobs:
            seg = seg_inputs(plans[j["name"]]["segments"], p.vocab)
            with torch.no_grad():
                h, logd = p.encode(seg)
                d = torch.exp(logd)
                F = int(math.ceil((0.11 + d.sum().item() + 0.25) / 0.01))
                t = frame_times(F)
                v, w = p.decode(h, seg, d, t[None], t_start=0.11)
                for seed in SEEDS:
                    torch.manual_seed(1000 * seed + int(j["name"][1:]))
                    y = pipe(v, w, t, torch.tensor([110.0], device=DEV))[0][0]
                    audio.setdefault(f"{name} #{seed}", {})[j["name"]] = y.cpu().numpy()
    # write audio, judge
    texts = {j["name"]: t for j, t in zip(jobs, items)}
    results = {}
    for judge in ("small", "base"):
        asr = WhisperModel(judge, device="cpu", compute_type="int8")
        for cond, aud in audio.items():
            e = k = 0; hyps = {}
            for n, y in aud.items():
                if n not in [f"s{i:02d}" for i in range(40)]:
                    continue
                y16 = resample_poly(y / (np.abs(y).max() + 1e-9) * 0.6, 2, 3).astype(np.float32)
                hyp = " ".join(s.text for s in asr.transcribe(y16, language="fr", beam_size=1)[0])
                ee, kk = wer(texts[n], hyp); e += ee; k += kk; hyps[n] = hyp
            results.setdefault(cond, {})[f"wer_{judge}"] = 100 * e / k
            results[cond]["hyp_" + judge] = hyps
            print(f"[whisper-{judge}] {cond:34s} WER {100 * e / k:5.1f}%", flush=True)
    for cond, aud in audio.items():
        if "#" in cond and not cond.endswith("#0"):
            continue
        d = f"{OUT}/{cond.replace(' #0', '').replace(' / ', '_').replace(' ', '_').replace('(', '').replace(')', '')}"
        d = d.replace(" #0", "")
        os.makedirs(d, exist_ok=True)
        for n, y in aud.items():
            sf.write(f"{d}/{n}.wav", (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32), 24000)
        results[cond]["duration_s_mean"] = float(np.mean([len(y) / 24000 for y in aud.values()]))
    # realism: WavLM embeddings vs the cached real MLS chunks / engine renders (scripts/realism_metrics.py)
    from realism_metrics import Embedder, frechet
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    cache = np.load("data/realism/embeddings.npz")
    real, eng = cache["real"], cache["engine_defaults"]
    sc = StandardScaler().fit(np.vstack([real, eng]))
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(np.vstack([real, eng])), [1] * len(real) + [0] * len(eng))
    pca = PCA(16, random_state=0).fit(np.vstack([real, eng]))
    emb = Embedder()
    for cond, aud in audio.items():
        clips = [resample_poly(y, 2, 3).astype(np.float32) for n, y in aud.items() if n.startswith("s") and int(n[1:]) < 40]
        E = emb(clips)
        results[cond]["realism_score"] = float(clf.decision_function(sc.transform(E)).mean())
        results[cond]["frechet16_to_real"] = frechet(pca.transform(real), pca.transform(E))
        print(f"[realism] {cond:34s} classifier score {results[cond]['realism_score']:6.2f} (real ~ +7, engine ~ -7) | Frechet-16 to real {results[cond]['frechet16_to_real']:.2f}", flush=True)
    summary = {}
    for cond, res in results.items():
        base = cond.split(" #")[0]
        for k, v in res.items():
            if isinstance(v, (int, float)):
                summary.setdefault(base, {}).setdefault(k, []).append(v)
    print("\nsummary (torch conditions: mean +- sd over 3 noise seeds):")
    for base, res in summary.items():
        print(f"  {base:34s} " + " | ".join(f"{k} {np.mean(v):.2f}" + (f" +- {np.std(v):.2f}" if len(v) > 1 else "") for k, v in res.items()))
    json.dump(dict(results=results, summary={b: {k: [float(x) for x in v] for k, v in r.items()} for b, r in summary.items()}, texts=texts), open(f"{OUT}/results.json", "w"), ensure_ascii=False, indent=1)
    print("audio and results in", OUT)


if __name__ == "__main__":
    main()
