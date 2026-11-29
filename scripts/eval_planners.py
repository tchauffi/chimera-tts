"""Compare TTS planners end to end: realism and intelligibility, physics only and through the enhancer.

usage: python scripts/eval_planners.py <name>=<planner checkpoint> [...]     (env ENHANCER: enhancer checkpoint)
Sentences: the 40 held-out French ones (tts_baseline.sentences) and 20 English LibriTTS-R ones, male body (renderer with
the breathy pulse; a planner with a body input gets the male preset), one noise seed. Conditions per planner: physics
only, enhancer at 50 % and 100 % (Vocos). Scores: WavLM realism classifier (real ~ +5), Frechet to real, WER (Whisper-base).
Writes data/examples/planners/<name>_<lang><i>_<cond>.wav for the first 3 sentences of each language.
"""
import os
import sys

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

DEV = "cuda"
OUT = "data/examples/planners"


def main():
    from vocos import Vocos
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
    pipe = Pipeline(load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_breathy.pt").to(DEV))
    G = load_enhancer(os.environ.get("ENHANCER", "data/enhancer.pt")); voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
    P = np.load("data/enh/pairs.npz"); z0 = torch.tensor(P["z"][P["split"] == "train"].mean(0), device=DEV)[None].float()
    male = {k: torch.tensor([v], device=DEV) for k, v in mix(0.0, 0.0).items()}
    vmale = voice_norm(male)
    sets = {"fr": [it[0] for it in sentences("fr", 40)], "en": [it[0] for it in sentences("en", 20)]}
    jobs = [{"name": f"{l}{i}", "ipa": to_ipa(t, l), "params": {}} for l, ts in sets.items() for i, t in enumerate(ts)]
    plans = plan(jobs)
    cache = np.load("data/realism/embeddings.npz"); R, Eng = cache["real"], cache["engine_defaults"]
    sc = StandardScaler().fit(np.vstack([R, Eng])); clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(np.vstack([R, Eng])), [1] * len(R) + [0] * len(Eng))
    pca = PCA(16, random_state=0).fit(np.vstack([R, Eng])); emb = Embedder(); asr = WhisperModel("base", device="cpu", compute_type="int8")
    norm = lambda y: (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)
    for spec in sys.argv[1:]:
        name, path = spec.split("=", 1)
        p = load_planner(path, DEV); p.eval()
        clips = {}
        with torch.no_grad():
            for lang, ts in sets.items():
                for i, t_ in enumerate(ts):
                    seg = seg_inputs(plans[f"{lang}{i}"]["segments"], p.vocab, lang)
                    if p.n_voice:
                        seg["voice"] = vmale
                    h, logd = p.encode(seg); d = torch.exp(logd)
                    F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
                    v, w = p.decode(h, seg, d, t[None], t_start=0.11)
                    torch.manual_seed(i); y = pipe(v, w, t, torch.tensor([110.0], device=DEV), male)[0][0]
                    m = voc.feature_extractor(level(y[None])); me = G(m, z0, torch.tensor([1], device=DEV))
                    for cond, a in (("physics", None), ("enh50", 0.5), ("enh100", 1.0)):
                        yy = y.cpu().numpy() if a is None else voc.decode(m + a * (me - m))[0, : y.shape[0]].cpu().numpy()
                        clips.setdefault((lang, cond), []).append(yy)
                        if i < 3:
                            sf.write(f"{OUT}/{name}_{lang}{i}_{cond}.wav", norm(yy), 24000)
        for (lang, cond), cl in clips.items():
            E = emb([resample_poly(y, 2, 3).astype(np.float32) for y in cl])
            e = k = 0
            for y, tx in zip(cl, sets[lang]):
                hyp = " ".join(s.text for s in asr.transcribe(resample_poly(norm(y), 2, 3).astype(np.float32), language=lang, beam_size=1)[0])
                if lang == "en":
                    import re
                    tx, hyp = re.sub(r"[^a-z' ]", " ", tx.lower()), re.sub(r"[^a-z' ]", " ", hyp.lower())
                ee, kk = wer(tx, hyp); e += ee; k += kk
            print(f"  {name:10s} {lang} {cond:8s} realism {clf.decision_function(sc.transform(E)).mean():+.2f}  Frechet {frechet(pca.transform(R), pca.transform(E)):.2f}  WER {100 * e / k:5.1f}%  "
                  f"mean duration {np.mean([len(y) for y in cl]) / 24000:.2f} s", flush=True)


if __name__ == "__main__":
    main()
