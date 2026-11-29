"""Compare full TTS stacks as the UI runs them: planner -> physics -> enhancer at a strength -> Vocos.

usage: python scripts/eval_stack.py
Stacks: "current" (data/renderer_breathy.pt, enhancer_ttsmix with the 16-d mean z), "damped" (data/renderer_losses.pt:
airway losses fitted to real formant bandwidths, enhancer_damped with the 64-d mean z of pairs_damped_multi.npz). Male
body, stage C v2 planner, the 40 held-out French and 20 English sentences (tts_baseline.sentences), one noise seed.
Scores: WavLM realism classifier (real ~ +5), Frechet to real, WER (Whisper base); formant bandwidths B1-B3 (LPC) of the
outputs. Writes data/examples/stack/reel.wav (5 sentences; beeps: 1 current 50 %, 2 damped 50 %, 3 damped 100 %).
"""
import os
import re

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

DEV = "cuda"
SR = 24000
OUT = "data/examples/stack"
STACKS = {"current": ("data/renderer_breathy.pt", "data/enhancer_ttsmix.pt", "data/enh/pairs.npz"),
          "damped": ("data/renderer_losses.pt", "data/enhancer_damped.pt", "data/enh/pairs_damped_multi.npz")}
CONDS = [("current", 0.5), ("damped", 0.5), ("damped", 1.0)]


def main():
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
    os.makedirs(OUT, exist_ok=True); os.makedirs("data/source_sweep/dump", exist_ok=True)
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
    P = load_planner("data/planner_stageC_phones.pt", DEV).eval()
    male = {k: torch.tensor([v], device=DEV) for k, v in mix(0.0, 0.0).items()}
    S = {}
    for name, (rp, ep, pp) in STACKS.items():
        z = np.load(pp)
        S[name] = (Pipeline(load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), rp).to(DEV)), load_enhancer(ep),
                   torch.tensor(z["z"][z["split"] == "train"].mean(0), device=DEV)[None].float())
    sets = {"fr": [it[0] for it in sentences("fr", 40)], "en": [it[0] for it in sentences("en", 20)]}
    jobs = [{"name": f"{l}{i}", "ipa": to_ipa(t, l), "params": {}} for l, ts in sets.items() for i, t in enumerate(ts)]
    plans = plan(jobs)
    clips = {}
    with torch.no_grad():
        for lang, ts in sets.items():
            for i, _ in enumerate(ts):
                seg = seg_inputs(plans[f"{lang}{i}"]["segments"], P.vocab, lang); seg["voice"] = voice_norm(male)
                h, logd = P.encode(seg); d = torch.exp(logd)
                F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
                v, w = P.decode(h, seg, d, t[None], t_start=0.11)
                for name, (pipe, G, z0) in S.items():
                    torch.manual_seed(i); y = pipe(v, w, t, torch.tensor([110.0], device=DEV), male)[0][0]
                    m = voc.feature_extractor(level(y[None])); me = G(m, z0, torch.tensor([1], device=DEV))
                    for nm, a in CONDS:
                        if nm == name:
                            clips.setdefault((nm, a, lang), []).append(voc.decode(m + a * (me - m))[0, : y.shape[0]].cpu().numpy())
    norm = lambda y: (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)
    cache = np.load("data/realism/embeddings.npz"); R, Eng = cache["real"], cache["engine_defaults"]
    sc = StandardScaler().fit(np.vstack([R, Eng])); clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(np.vstack([R, Eng])), [1] * len(R) + [0] * len(Eng))
    pca = PCA(16, random_state=0).fit(np.vstack([R, Eng])); emb = Embedder(); asr = WhisperModel("base", device="cpu", compute_type="int8")
    for (nm, a, lang), cl in clips.items():
        E = emb([resample_poly(y, 2, 3).astype(np.float32) for y in cl])
        e = k = 0
        for y, tx in zip(cl, sets[lang]):
            hyp = " ".join(s.text for s in asr.transcribe(resample_poly(norm(y), 2, 3).astype(np.float32), language=lang, beam_size=1)[0])
            if lang == "en":
                tx, hyp = re.sub(r"[^a-z' ]", " ", tx.lower()), re.sub(r"[^a-z' ]", " ", hyp.lower())
            ee, kk = wer(tx, hyp); e += ee; k += kk
        B = []
        for y in cl[:12]:
            import librosa
            f0, vf, _ = librosa.pyin(resample_poly(y, 2, 3).astype(np.float64), fmin=60, fmax=300, sr=16000, frame_length=1024, hop_length=160)
            B.append(formants(norm(y), vf[: len(y) // 240]))
        b = np.nanmedian(np.array(B), 0)
        print(f"  {nm:8s} {int(a * 100):3d}% {lang}  realism {clf.decision_function(sc.transform(E)).mean():+.2f}  Frechet {frechet(pca.transform(R), pca.transform(E)):.2f}  "
              f"WER {100 * e / k:5.1f}%  B1-B3 {b[0]:.0f} / {b[1]:.0f} / {b[2]:.0f} Hz", flush=True)
    gap = np.zeros(int(0.4 * SR), np.float32)

    def beeps(n):
        t = np.arange(int(0.08 * SR)) / SR; b = (0.25 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
        return np.concatenate(sum([[b, np.zeros(int(0.08 * SR), np.float32)] for _ in range(n)], []))
    reel = []
    for lang, idx in (("fr", 0), ("fr", 1), ("fr", 2), ("en", 0), ("en", 1)):
        for n, (nm, a) in enumerate(CONDS):
            y = norm(clips[(nm, a, lang)][idx]); sf.write(f"{OUT}/{lang}{idx}_{nm}_{int(a * 100)}.wav", y, SR)
            reel += [beeps(n + 1), gap, y, gap]
        reel.append(np.zeros(SR, np.float32))
    sf.write(f"{OUT}/reel.wav", np.concatenate(reel), SR)
    print(f"-> {OUT}/reel.wav")


if __name__ == "__main__":
    main()
