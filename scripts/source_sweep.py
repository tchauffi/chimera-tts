"""Sweep the glottal source's micro-variation and voice quality, scored for realism.

usage: python scripts/source_sweep.py
Sets: (1) TTS v5 on 20 held-out French sentences (planner tracks, renderer v7, male body);
      (2) S2S resynthesis of 16 recordings by unseen speakers (voice autoencoder v3: their own timing, pitch and
          articulation, the oracle for the renderer).
Settings: jitter (relative sd of cycle-scale pitch perturbation), shimmer (amplitude), drift (slow pitch wander), and a
constant voice quality vq (-1 breathy .. +1 pressed). Scores: the WavLM realism classifier (real speech ~ +6.4, trained
on real vs the Rust engine only) and the Frechet distance to real speech (16-d PCA of the same embeddings).
"""
import itertools
import json
import os
import sys

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import torch
from scipy.signal import resample_poly

from diff_chimera.geomnet import load_geomnet
from diff_chimera.planner import Planner
from diff_chimera.renderer import Pipeline, Renderer, load_calibration
from diff_chimera.s2s import MelFeatures, ssl_to_frames
from diff_chimera.voice_ae import load_voice_ae, pitch_stats, resynthesize

DEV = "cuda"


def main():
    from eval_tts import frame_times, plan, seg_inputs
    from realism_metrics import Embedder, frechet
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from train_voice_ae_real import crop, load_multi, tensors
    from tts_baseline import sentences, to_ipa
    os.makedirs("data/source_sweep/dump", exist_ok=True)
    r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_calib_v7.pt").to(DEV)
    pipe = Pipeline(r)
    # TTS tracks
    texts = [it[0] for it in sentences("fr", 40)][:20]
    jobs = [{"name": f"s{i:02d}", "ipa": to_ipa(t, "fr"), "params": {}} for i, t in enumerate(texts)]
    plans = plan(jobs)
    c = torch.load("data/planner_stageB_v5.pt", weights_only=False)
    p = Planner(c["vocab"]).to(DEV); p.load_state_dict(c["state"]); p.eval()
    tts = []
    with torch.no_grad():
        for j in jobs:
            seg = seg_inputs(plans[j["name"]]["segments"], p.vocab)
            h, logd = p.encode(seg); d = torch.exp(logd)
            F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
            v, w = p.decode(h, seg, d, t[None], t_start=0.11)
            tts.append((v, w, t))
    # S2S states (fixed: the sweep changes only the source)
    ae = load_voice_ae("data/voice_ae_real_v3.pt"); feats = MelFeatures().to(DEV)
    items, _ = load_multi()
    un = [it for it in items if it["split"] == "unseen"][::6][:16]
    s2s = []
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for it in un:
            cr = crop(it, rng, 600, False)
            aud, ssl, f0r, vm, mask, N = tensors([cr])
            st, z, body = ae(feats(aud, N), ssl, mask, pitch=pitch_stats(f0r, (vm > 0) & mask))
            st = dict(st); st["f0"] = torch.where(vm > 0, f0r, st["f0"])
            s2s.append((st, body, aud.shape[1]))
    cache = np.load("data/realism/embeddings.npz"); real, eng = cache["real"], cache["engine_defaults"]
    sc = StandardScaler().fit(np.vstack([real, eng]))
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(np.vstack([real, eng])), [1] * len(real) + [0] * len(eng))
    pca = PCA(16, random_state=0).fit(np.vstack([real, eng]))
    emb = Embedder()

    def score(clips):
        E = emb([resample_poly(y, 2, 3).astype(np.float32) for y in clips])
        return float(clf.decision_function(sc.transform(E)).mean()), frechet(pca.transform(real), pca.transform(E))

    def render(vq_const):
        out_t, out_s = [], []
        with torch.no_grad():
            for i, (v, w, t) in enumerate(tts):
                torch.manual_seed(i)
                steps = torch.round(t * 750.0).long()
                y = pipe(v, w, t, torch.tensor([110.0], device=DEV))[0][0] if vq_const == 0 else render_vq(v, w, t, vq_const)
                out_t.append(y.cpu().numpy())
            for i, (st, body, n) in enumerate(s2s):
                torch.manual_seed(100 + i)
                st2 = dict(st)
                if vq_const != 0:
                    st2["vq"] = torch.full_like(st["gate"], vq_const)
                from diff_chimera.s2s import state_to_src
                src = state_to_src(st2)
                if "vq" in st2:
                    src["vq"] = st2["vq"]
                y = r.render(r.geometry(st2["x"], body), src)[0][:n]
                out_s.append(y.cpu().numpy())
        return out_t, out_s

    def render_vq(v, w, t, q):
        from diff_chimera.renderer import SourceDynamics
        steps = torch.round(t * 750.0).long()
        x = r.dyn(v[..., :17], w[..., :17], steps)
        sd = SourceDynamics(pipe.base_abduction, pipe.pressure, torch.tensor([[110.0]], device=DEV))
        names = ("abduction", "closure", "breath", "f0")
        src = sd({f"{c_}_v": v[..., 17 + i] for i, c_ in enumerate(names)} | {f"{c_}_w": w[..., 17 + i] for i, c_ in enumerate(names)})
        src["vq"] = torch.full_like(src["f0"], q)
        return r.render(r.geometry(x), src)[0]

    results = []
    grid = [(j, s, d, 0.0) for j, s, d in itertools.product((0.0, 0.005, 0.01, 0.02), (0.0, 0.04, 0.08), (0.0, 0.01))]
    grid += [(0.0, 0.0, 0.0, q) for q in (-0.6, -0.3, 0.3, 0.6)]
    for jit, shim, drift, q in grid:
        r.jitter, r.shimmer, r.drift = jit, shim, drift
        yt, ys = render(q)
        (rt, ft), (rs, fs) = score(yt), score(ys)
        results.append(dict(jitter=jit, shimmer=shim, drift=drift, vq=q, tts_realism=rt, tts_frechet=ft, s2s_realism=rs, s2s_frechet=fs))
        print(f"  jitter {jit:.3f} shimmer {shim:.2f} drift {drift:.2f} vq {q:+.1f} | TTS realism {rt:+.2f} FD {ft:.2f} | S2S realism {rs:+.2f} FD {fs:.2f}", flush=True)
    json.dump(results, open("data/source_sweep/results.json", "w"), indent=1)
    best = max(results, key=lambda d: d["tts_realism"] + d["s2s_realism"])
    print("best (sum of realism scores):", best)


if __name__ == "__main__":
    main()
