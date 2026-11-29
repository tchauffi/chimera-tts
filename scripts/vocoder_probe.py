"""What does a neural vocoder alone do to the physics output? Re-vocode audio through its mel (Vocos, 24 kHz, LibriTTS).

usage: python scripts/vocoder_probe.py
Sets: real recordings of unseen speakers (sanity: should stay near real), TTS v5 (20 French sentences, breathy renderer),
S2S resynthesis (voice autoencoder v4, breathy renderer). Each as is and re-vocoded (audio -> Vocos mel -> Vocos).
Scores: WavLM realism classifier (real ~ +5), Frechet to real; WER (Whisper-base) for the TTS set.
Writes data/examples/vocoder/*.wav.
"""
import os

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

DEV = "cuda"


def main():
    from vocos import Vocos
    from diff_chimera.geomnet import load_geomnet
    from diff_chimera.planner import Planner
    from diff_chimera.renderer import Pipeline, Renderer, load_calibration
    from diff_chimera.s2s import MelFeatures, state_to_src
    from diff_chimera.voice_ae import load_voice_ae, pitch_stats
    from eval_tts import frame_times, plan, seg_inputs
    from faster_whisper import WhisperModel
    from realism_metrics import Embedder, frechet
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from train_voice_ae_real import crop, load_multi, tensors
    from tts_baseline import sentences, to_ipa, wer
    os.makedirs("data/examples/vocoder", exist_ok=True); os.makedirs("data/source_sweep/dump", exist_ok=True)
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
    revoc = lambda y: voc.decode(voc.feature_extractor(torch.tensor(y, device=DEV)[None]))[0, : len(y)].cpu().numpy()
    r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_breathy.pt").to(DEV)
    pipe = Pipeline(r)
    items = sentences("fr", 40)[:20]; texts = [it[0] for it in items]
    jobs = [{"name": f"s{i:02d}", "ipa": to_ipa(t, "fr"), "params": {}} for i, t in enumerate(texts)]
    plans = plan(jobs)
    c = torch.load("data/planner_stageB_v5.pt", weights_only=False); p = Planner(c["vocab"]).to(DEV); p.load_state_dict(c["state"]); p.eval()
    tts = []
    with torch.no_grad():
        for i, j in enumerate(jobs):
            seg = seg_inputs(plans[j["name"]]["segments"], p.vocab)
            h, logd = p.encode(seg); d = torch.exp(logd)
            F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
            v, w = p.decode(h, seg, d, t[None], t_start=0.11)
            torch.manual_seed(i); tts.append(pipe(v, w, t, torch.tensor([110.0], device=DEV))[0][0].cpu().numpy())
    ae = load_voice_ae("data/voice_ae_real_v4.pt"); feats = MelFeatures().to(DEV)
    its, _ = load_multi(); un = [it for it in its if it["split"] == "unseen"][::3][:16]
    real, s2s = [], []
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for i, it in enumerate(un):
            aud, ssl, f0r, vm, mask, N = tensors([crop(it, rng, 600, False)])
            st, z, body = ae(feats(aud, N), ssl, mask, pitch=pitch_stats(f0r, (vm > 0) & mask))
            st = dict(st); st["f0"] = torch.where(vm > 0, f0r, st["f0"])
            torch.manual_seed(100 + i)
            s2s.append(r.render(r.geometry(st["x"], body), state_to_src(st))[0][: aud.shape[1]].cpu().numpy()); real.append(aud[0].cpu().numpy())
    cache = np.load("data/realism/embeddings.npz"); R, Eng = cache["real"], cache["engine_defaults"]
    sc = StandardScaler().fit(np.vstack([R, Eng])); clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(np.vstack([R, Eng])), [1] * len(R) + [0] * len(Eng))
    pca = PCA(16, random_state=0).fit(np.vstack([R, Eng])); emb = Embedder(); asr = WhisperModel("base", device="cpu", compute_type="int8")

    def score(clips, texts=None):
        E = emb([resample_poly(y, 2, 3).astype(np.float32) for y in clips])
        out = f"realism {clf.decision_function(sc.transform(E)).mean():+.2f}  Frechet {frechet(pca.transform(R), pca.transform(E)):.2f}"
        if texts:
            e = k = 0
            for y, tx in zip(clips, texts):
                y16 = resample_poly(y / (np.abs(y).max() + 1e-9) * 0.6, 2, 3).astype(np.float32)
                ee, kk = wer(tx, " ".join(s.text for s in asr.transcribe(y16, language="fr", beam_size=1)[0])); e += ee; k += kk
            out += f"  WER {100 * e / k:.1f}%"
        return out

    with torch.no_grad():
        for name, clips, tx in (("real recordings", real, None), ("TTS v5 (breathy renderer)", tts, texts), ("S2S resynthesis", s2s, None)):
            rv = [revoc(y) for y in clips]
            print(f"  {name:28s} as is:       {score(clips, tx)}", flush=True)
            print(f"  {name:28s} re-vocoded:  {score(rv, tx)}", flush=True)
            for k in range(3):
                tag = name.split()[0].lower()
                sf.write(f"data/examples/vocoder/{tag}{k}_asis.wav", (clips[k] / (np.abs(clips[k]).max() + 1e-9) * 0.6).astype(np.float32), 24000)
                sf.write(f"data/examples/vocoder/{tag}{k}_revoc.wav", (rv[k] / (np.abs(rv[k]).max() + 1e-9) * 0.6).astype(np.float32), 24000)


if __name__ == "__main__":
    main()
