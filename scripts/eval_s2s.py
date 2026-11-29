"""Evaluate speech-to-speech resynthesis of held-out real recordings through the physics.

usage: python scripts/eval_s2s.py [encoder checkpoints...]   (default: data/s2s_encoder.pt data/s2s_encoder_real_v1.pt)
Held-out recordings: the validation split of train_s2s_real.py (5% by name hash + the TTS test utterances), up to 12 s.
Each is resynthesised (encoder -> state -> GeomNet + renderer, noise seed 0) and judged against its transcript:
  WER (Whisper small and base, French for MLS, English for LibriTTS-R), next to the original recording's WER (floor)
  log-mel distance to the original (RMS-normalised, floor 50 dB below the original's peak; as in training)
  f0 error on pYIN-voiced frames (median relative), WavLM realism classifier score (as eval_tts.py)
Writes data/eval_s2s/results.json and wavs (original + each encoder) for the first 8 recordings.
"""
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

from diff_chimera.geomnet import load_geomnet
from diff_chimera.renderer import Renderer, load_calibration
from diff_chimera.s2s import MelFeatures, load_s2s, resynthesize
from train_s2s_real import crop_batch, load_real
from tts_baseline import wer

DEV = "cuda"
OUT = "data/eval_s2s"
MAX_FRAMES = 1200


def transcripts():
    t = {}
    for line in open("data/corpora/mls_fr_raw/data/mls_french/dev/transcripts.txt"):
        uid, txt = line.rstrip("\n").split("\t"); t[uid] = txt
    return t


def text_of(name, mls):
    if name.startswith("mls"):
        return mls.get(os.path.splitext(os.path.basename(name))[0]), "fr"
    p = os.path.join("data/corpora", name.replace(".wav", ".normalized.txt"))
    return (open(p).read().strip() if os.path.exists(p) else None), "en"


def norm_en(s):
    return re.sub(r"[^a-z' ]", " ", s.lower())


def main():
    ckpts = sys.argv[1:] or ["data/s2s_encoder.pt", "data/s2s_encoder_real_v1.pt"]
    os.makedirs(OUT, exist_ok=True)
    _, va = load_real()
    mls = transcripts()
    va = [it for it in va if text_of(it["name"], mls)[0]]
    print(f"{len(va)} held-out recordings ({sum(it['name'].startswith('mls') for it in va)} French)", flush=True)
    r = load_calibration(Renderer(geomnet=load_geomnet()), "data/renderer_calib_v6.pt").to(DEV)
    feats = MelFeatures().to(DEV)
    melspec = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=240, n_mels=80, f_min=40, f_max=12000, power=1.0).to(DEV)
    rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt() + 1e-9
    audio = {"original": {}}
    res = {"original": {"mel": [], "f0": []}}
    for ck in ckpts:
        enc = load_s2s(ck); name = os.path.basename(ck).replace(".pt", "")
        audio[name] = {}; res[name] = {"mel": [], "f0": []}
        for i, it in enumerate(va):
            aud, ssl, f0r, vm, mask, N, _ = crop_batch([it], np.random.default_rng(0), max_frames=MAX_FRAMES, train=False)
            with torch.no_grad():
                st = enc(feats(aud, N), ssl if enc.use_ssl else None)
                torch.manual_seed(0)
                y = resynthesize(r, st)[:, : aud.shape[1]]
                Mg, Mr = melspec(y / rms(y)), melspec(aud / rms(aud))
                floor = Mr.amax(dim=(1, 2), keepdim=True) * 10 ** (-50 / 20)
                res[name]["mel"].append((torch.log(Mg + floor) - torch.log(Mr + floor)).abs().mean().item())
                v = vm[0] > 0
                if v.any():
                    res[name]["f0"].append(((st["f0"][0] - f0r[0]).abs() / f0r[0])[v].median().item())
            audio[name][it["name"]] = y[0].cpu().numpy()
            audio["original"][it["name"]] = aud[0].cpu().numpy()
        print(f"  {name}: log-mel {np.mean(res[name]['mel']):.3f}, f0 error (median, voiced) {100 * np.mean(res[name]['f0']):.1f}%", flush=True)
    summary = {}
    for judge in ("small", "base"):
        asr = WhisperModel(judge, device="cpu", compute_type="int8")
        for cond, aud in audio.items():
            e = {"fr": [0, 0], "en": [0, 0]}
            for it in va:
                txt, lang = text_of(it["name"], mls)
                y = aud[it["name"]]
                y16 = resample_poly(y / (np.abs(y).max() + 1e-9) * 0.6, 2, 3).astype(np.float32)
                hyp = " ".join(s.text for s in asr.transcribe(y16, language=lang, beam_size=1)[0])
                if lang == "en":
                    txt, hyp = norm_en(txt), norm_en(hyp)
                ee, kk = wer(txt, hyp); e[lang][0] += ee; e[lang][1] += kk
            for lang in e:
                if e[lang][1]:
                    summary.setdefault(cond, {})[f"wer_{judge}_{lang}"] = 100 * e[lang][0] / e[lang][1]
            print(f"[whisper-{judge}] {cond:28s} " + " ".join(f"{l} WER {100 * a / b:5.1f}%" for l, (a, b) in e.items() if b), flush=True)
    from realism_metrics import Embedder
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    cache = np.load("data/realism/embeddings.npz"); real, eng = cache["real"], cache["engine_defaults"]
    sc = StandardScaler().fit(np.vstack([real, eng]))
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(np.vstack([real, eng])), [1] * len(real) + [0] * len(eng))
    emb = Embedder()
    for cond, aud in audio.items():
        E = emb([resample_poly(y, 2, 3).astype(np.float32) for y in aud.values()])
        summary.setdefault(cond, {})["realism_score"] = float(clf.decision_function(sc.transform(E)).mean())
        if res.get(cond, {}).get("mel"):
            summary[cond]["logmel"] = float(np.mean(res[cond]["mel"])); summary[cond]["f0_err_pct"] = 100 * float(np.mean(res[cond]["f0"]))
        print(f"  {cond:28s} " + " | ".join(f"{k} {v:.2f}" for k, v in summary[cond].items()), flush=True)
    for cond, aud in audio.items():
        d = f"{OUT}/{cond}"; os.makedirs(d, exist_ok=True)
        for it in va[:8]:
            y = aud[it["name"]]
            sf.write(f"{d}/{os.path.splitext(os.path.basename(it['name']))[0]}.wav", (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32), 24000)
    json.dump(dict(summary=summary, items=[it["name"] for it in va]), open(f"{OUT}/results.json", "w"), indent=1)
    print("results and audio in", OUT)


if __name__ == "__main__":
    main()
