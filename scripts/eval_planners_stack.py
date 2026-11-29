"""Compare TTS planners through the UI's stack (damped physics, enhancer_damped at 100 %, Vocos).

usage: python scripts/eval_planners_stack.py name=planner.pt[@style][@tau] [...]
  style (planners with a style input): zero (the prior mean, default), mean (the average code of every recording in
  data/style_*.npz), or a recording name in them; tau: sampling temperature of the planner's prior (segment_noise,
  0 = its mean; needs the scale head). Env ENH: the enhancer (default data/enhancer_damped.pt).
Male body, the 40 held-out French and 20 English sentences (tts_baseline.sentences), one noise seed, as eval_stack.py.
Scores: WavLM realism classifier (real ~ +5), Frechet to real, WER (Whisper base, greedy), formant bandwidths B1-B3.
Writes data/examples/planners_stack/reel.wav (5 sentences; beeps n = the n-th planner given).
"""
import os
import re
import sys

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

DEV = "cuda"
SR = 24000
OUT = "data/examples/planners_stack"


def main():
    import librosa
    from vocos import Vocos
    from diag_metallic import formants
    from diff_chimera.body import mix
    from diff_chimera.enhancer import level, load_enhancer
    from diff_chimera.geomnet import load_geomnet
    from diff_chimera.planner import load_planner
    from diff_chimera.renderer import Pipeline, Renderer, load_calibration
    from diff_chimera.voice_ae import voice_norm
    from eval_tts import frame_times, plan
    from faster_whisper import WhisperModel
    from make_examples import seg_inputs
    from realism_metrics import Embedder, frechet
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from tts_baseline import sentences, to_ipa, wer
    from diff_chimera.planner import segment_noise
    planners = []
    for a in sys.argv[1:]:
        nm, spec = a.split("=", 1)
        parts = spec.split("@")
        planners.append((nm, parts[0], parts[1] if len(parts) > 1 else "zero", float(parts[2]) if len(parts) > 2 else 0.0))
    import glob
    codes = {}
    for f in glob.glob("data/style_*.npz"):
        z_ = np.load(f)
        for n_, sp_, mu_ in zip(z_["names"], z_["speaker"], z_["mu"]):
            codes[str(n_)] = (str(sp_), mu_)

    def style_vec(kind, dim):
        if kind == "zero":
            return np.zeros(dim, np.float32)
        if kind == "mean":  # the average code of every recording
            return np.mean([mu_ for _, mu_ in codes.values()], 0).astype(np.float32)
        return codes[kind][1].astype(np.float32)
    os.makedirs(OUT, exist_ok=True); os.makedirs("data/source_sweep/dump", exist_ok=True)
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
    pipe = Pipeline(load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_losses.pt").to(DEV))
    G = load_enhancer(os.environ.get("ENH", "data/enhancer_damped.pt"))
    zz = np.load("data/enh/pairs_damped_multi.npz"); z0 = torch.tensor(zz["z"][zz["split"] == "train"].mean(0), device=DEV)[None].float()
    male = {k: torch.tensor([v], device=DEV) for k, v in mix(0.0, 0.0).items()}
    sets = {"fr": [it[0] for it in sentences("fr", 40)], "en": [it[0] for it in sentences("en", 20)]}
    jobs = [{"name": f"{l}{i}", "ipa": to_ipa(t, l), "params": {}} for l, ts in sets.items() for i, t in enumerate(ts)]
    plans = plan(jobs)
    clips = {}
    with torch.no_grad():
        for name, path, sty, tau in planners:
            P = load_planner(path, DEV).eval()
            zs = torch.tensor(style_vec(sty, P.n_style), device=DEV)[None] if P.n_style else None
            for lang, ts in sets.items():
                for i, _ in enumerate(ts):
                    seg = seg_inputs(plans[f"{lang}{i}"]["segments"], P.vocab, lang); seg["voice"] = voice_norm(male)
                    if zs is not None:
                        seg["style"] = zs
                    h, logd = P.encode(seg); d = torch.exp(logd)
                    F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
                    v, w = P.decode(h, seg, d, t[None], t_start=0.11)
                    eps = segment_noise(P, tau, seed=i)
                    if eps is not None:  # a sample of the prior: articulators (normalised by range) and log f0
                        from diff_chimera.geomnet import A_MAX, A_MIN
                        span = (torch.tensor(A_MAX) - torch.tensor(A_MIN)).to(DEV)
                        v = v.clone(); v[..., :17] = v[..., :17] + eps[..., :17] * span
                        v[..., 20] = v[..., 20] * torch.exp(eps[..., 19])
                    torch.manual_seed(i); y = pipe(v, w, t, torch.tensor([110.0], device=DEV), male)[0][0]
                    m = voc.feature_extractor(level(y[None]))
                    clips.setdefault((name, lang), []).append(voc.decode(G(m, z0, torch.tensor([1], device=DEV)))[0, : y.shape[0]].cpu().numpy())
            del P
    norm = lambda y: (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)
    cache = np.load("data/realism/embeddings.npz"); R, Eng = cache["real"], cache["engine_defaults"]
    sc = StandardScaler().fit(np.vstack([R, Eng])); clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(np.vstack([R, Eng])), [1] * len(R) + [0] * len(Eng))
    pca = PCA(16, random_state=0).fit(np.vstack([R, Eng])); emb = Embedder(); asr = WhisperModel("base", device="cpu", compute_type="int8")
    for (nm, lang), cl in clips.items():
        E = emb([resample_poly(y, 2, 3).astype(np.float32) for y in cl])
        e = k = 0
        for y, tx in zip(cl, sets[lang]):
            hyp = " ".join(s.text for s in asr.transcribe(resample_poly(norm(y), 2, 3).astype(np.float32), language=lang, beam_size=1)[0])
            if lang == "en":
                tx, hyp = re.sub(r"[^a-z' ]", " ", tx.lower()), re.sub(r"[^a-z' ]", " ", hyp.lower())
            ee, kk = wer(tx, hyp); e += ee; k += kk
        B = []
        for y in cl[:12]:
            f0, vf, _ = librosa.pyin(resample_poly(y, 2, 3).astype(np.float64), fmin=60, fmax=300, sr=16000, frame_length=1024, hop_length=160)
            B.append(formants(norm(y), vf[: len(y) // 240]))
        b = np.nanmedian(np.array(B), 0)
        print(f"  {nm:12s} {lang}  realism {clf.decision_function(sc.transform(E)).mean():+.2f}  Frechet {frechet(pca.transform(R), pca.transform(E)):.2f}  "
              f"WER {100 * e / k:5.1f}%  B1-B3 {b[0]:.0f} / {b[1]:.0f} / {b[2]:.0f} Hz", flush=True)
    gap = np.zeros(int(0.4 * SR), np.float32)

    def beeps(n):
        tt = np.arange(int(0.08 * SR)) / SR; bb = (0.25 * np.sin(2 * np.pi * 880 * tt)).astype(np.float32)
        return np.concatenate(sum([[bb, np.zeros(int(0.08 * SR), np.float32)] for _ in range(n)], []))
    reel = []
    for lang, idx in (("en", 0), ("en", 1), ("en", 2), ("fr", 0), ("fr", 1)):
        for n, (nm, *_) in enumerate(planners):
            y = norm(clips[(nm, lang)][idx]); sf.write(f"{OUT}/{lang}{idx}_{nm}.wav", y, SR)
            reel += [beeps(n + 1), gap, y, gap]
        reel.append(np.zeros(SR, np.float32))
    sf.write(f"{OUT}/reel.wav", np.concatenate(reel), SR)
    print(f"-> {OUT}/reel.wav")


if __name__ == "__main__":
    main()
