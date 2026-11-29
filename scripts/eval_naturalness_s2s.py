"""Realism of speech-to-speech resynthesis (the renderer's naturalness with real timing, pitch and articulation).

usage: python scripts/eval_naturalness_s2s.py <name>=<voice AE ckpt>:<renderer calibration>:<vq|novq> [...]
32 recordings of the 10 unseen speakers (first 6 s, word-aligned), measured pitch on voiced frames. Scores: the WavLM
realism classifier (trained on real speech vs the Rust engine only; real recordings ~ +5) and the Frechet distance to
real speech, plus the voice-quality error (H1-H2 / H1-H4 vs the real recording, dB) and the learned vq statistics.
"""
import sys

import numpy as np
import torch
from scipy.signal import resample_poly

from diff_chimera.geomnet import load_geomnet
from diff_chimera.renderer import Renderer, load_calibration
from diff_chimera.s2s import MelFeatures, state_to_src
from diff_chimera.voice_ae import load_voice_ae, pitch_stats
from diff_chimera.voice_quality import harmonic_measures

DEV = "cuda"


def main():
    from realism_metrics import Embedder, frechet
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from train_voice_ae_real import crop, load_multi, tensors
    feats = MelFeatures().to(DEV)
    items, _ = load_multi()
    un = [it for it in items if it["split"] == "unseen"][::3][:32]
    cache = np.load("data/realism/embeddings.npz"); real, eng = cache["real"], cache["engine_defaults"]
    sc = StandardScaler().fit(np.vstack([real, eng]))
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(np.vstack([real, eng])), [1] * len(real) + [0] * len(eng))
    pca = PCA(16, random_state=0).fit(np.vstack([real, eng])); emb = Embedder()

    def score(clips):
        E = emb([resample_poly(y, 2, 3).astype(np.float32) for y in clips])
        return float(clf.decision_function(sc.transform(E)).mean()), frechet(pca.transform(real), pca.transform(E))

    reals = None
    for spec in sys.argv[1:]:
        name, rest = spec.split("=", 1)
        ae_path, calib, mode = rest.split(":")
        ae = load_voice_ae(ae_path)
        r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), calib).to(DEV)
        rng = np.random.default_rng(0); clips, rl, err, vqs = [], [], [], []
        with torch.no_grad():
            for i, it in enumerate(un):
                aud, ssl, f0r, vm, mask, N = tensors([crop(it, rng, 600, False)])
                st, z, body = ae(feats(aud, N), ssl, mask, pitch=pitch_stats(f0r, (vm > 0) & mask))
                st = dict(st); st["f0"] = torch.where(vm > 0, f0r, st["f0"])
                src = state_to_src(st)
                if mode == "vq" and "vq" in st:
                    src["vq"], src["asp"] = st["vq"], st["asp"]
                    vqs.append(st["vq"][0][st["gate"][0] > 0.5].cpu().numpy())
                torch.manual_seed(100 + i)
                y = r.render(r.geometry(st["x"], body), src)[:, : aud.shape[1]]
                hg, hr = harmonic_measures(y, f0r, N), harmonic_measures(aud, f0r, N)
                both = (vm[0] > 0) & (st["gate"][0] > 0.5)
                if both.any():
                    err.append(((hg["H1H2"][0] - hr["H1H2"][0]).abs()[both].mean().item(), (hg["H1H2"][0] - hr["H1H2"][0])[both].mean().item()))
                clips.append(y[0].cpu().numpy()); rl.append(aud[0].cpu().numpy())
        if reals is None:
            reals = rl
        rs, fd = score(clips)
        e = np.array(err)
        extra = ""
        if vqs:
            v = np.concatenate(vqs); extra = f" | learned vq mean {v.mean():+.2f} sd {v.std():.2f}"
        print(f"  {name:34s} realism {rs:+.2f}  Frechet {fd:.2f}  | H1-H2 error {e[:, 0].mean():.1f} dB (bias {e[:, 1].mean():+.1f}){extra}", flush=True)
    rs, fd = score(reals)
    print(f"  {'real recordings':34s} realism {rs:+.2f}  Frechet {fd:.2f}")


if __name__ == "__main__":
    main()
