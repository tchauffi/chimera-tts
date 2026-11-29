"""Stage 1: do learned (real-speech) word durations help French intelligibility? Whisper WER, paired, 40 test sentences.

usage: python scripts/tts_stage1.py [n_sentences]
"""
import json
import pickle
import subprocess
import sys
import time

import librosa
import numpy as np
from faster_whisper import WhisperModel

from build_durations import word_ipa
from tts_baseline import sentences, wer

SPEAK = "./exporter/target/release/speak"


def feats(word, ipa, nat, n_ph, n_v, pos):
    return [np.log(nat), n_ph, n_v, len(word), min(pos, 10), int("ˈ" in ipa), int(n_v == 1 and n_ph <= 3)]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    gb = pickle.load(open("data/duration_model.pkl", "rb"))["gb"]
    asr = WhisperModel("small", device="cpu", compute_type="int8")
    items = sentences("fr", n)
    prep = []
    for it in items:
        words = it[0].split()
        ipas = word_ipa(words)
        segs = json.loads(subprocess.run([SPEAK, " ".join(ipas), "/dev/null", "--list-segments"], capture_output=True, text=True).stdout)
        nat = {}
        for s in segs:
            d = nat.setdefault(s["word"], [0.0, 0, 0]); d[0] += s["dur"]; d[1] += 1; d[2] += s["kind"] == "vowel"
        yhat = np.array([gb.predict([feats(w, ipas[k], nat[k][0], nat[k][1], nat[k][2], k)])[0] for k, w in enumerate(words)])
        prep.append((it[0], " ".join(ipas), yhat))
    all_y = np.concatenate([p[2] for p in prep])
    print(f"predicted real/natural duration over the test words: x{np.exp(all_y.mean()):.2f} on average (log-sd {all_y.std():.2f})", flush=True)

    def conds(yhat):
        rel = yhat - yhat.mean()
        return {
            "base (natural durations)": [],
            "uniform slowdown x1.54 (rate 0.65)": ["--rate", "0.65"],
            "learned real word durations": ["--word-scales", ",".join(f"{np.exp(v):.3f}" for v in yhat)],
            "learned rhythm, mean x1.54": ["--word-scales", ",".join(f"{1.54 * np.exp(v):.3f}" for v in rel)],
        }
    res = {}
    for name in conds(prep[0][2]):
        t0 = time.time(); errs = []
        for ref, ipa, yhat in prep:
            extra = conds(yhat)[name]
            subprocess.run([SPEAK, ipa, "data/_s1.f32"] + extra, check=True, capture_output=True)
            y = librosa.resample(np.fromfile("data/_s1.f32", dtype="<f4"), orig_sr=48000, target_sr=16000)
            hyp = " ".join(s.text for s in asr.transcribe(y, language="fr", beam_size=1)[0])
            errs.append(wer(ref, hyp))
        res[name] = errs
        e, k = sum(x[0] for x in errs), sum(x[1] for x in errs)
        print(f"{name:38s} WER {100 * e / k:5.1f}%  ({e}/{k})  [{time.time() - t0:.0f}s]", flush=True)
    base = np.array([x[0] for x in res["base (natural durations)"]])
    print("\nPaired change vs base (errors/sentence; negative = better):")
    for name, errs in res.items():
        if name.startswith("base"): continue
        d = np.array([x[0] for x in errs]) - base
        print(f"  {name:38s} {d.mean():+.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f}   better {(d < 0).sum()} / worse {(d > 0).sum()}")


if __name__ == "__main__":
    main()
