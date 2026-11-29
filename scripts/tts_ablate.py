"""Single-factor ablations of the French baseline (Whisper WER on the same sentences, paired).

usage: python scripts/tts_ablate.py [n_sentences]
Writes data/tts_ablate/results4.json (reference, IPA and Whisper output per setting and sentence).
"""
import json
import os
import subprocess
import sys
import time

import librosa
import numpy as np
from faster_whisper import WhisperModel

from tts_baseline import sentences, to_ipa, wer

SPEAK = "./exporter/target/release/speak"
ident = lambda s: s
SETTINGS = {
    "base": (ident, []),
    "rate 0.65 (control)": (ident, ["--rate", "0.65"]),
    "articulator speed x2": (ident, ["--speed", "2"]),
    "articulator speed x3": (ident, ["--speed", "3"]),
    "speed x2 + rate 0.85": (ident, ["--speed", "2", "--rate", "0.85"]),
}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    out = "data/tts_ablate"; os.makedirs(out, exist_ok=True)
    asr = WhisperModel("small", device="cpu", compute_type="int8")
    items = sentences("fr", n)
    ipas = [to_ipa(it[0], "fr") for it in items]
    res = {}
    for name, (tf, extra) in SETTINGS.items():
        t0 = time.time(); rows = []
        for i, (it, ipa) in enumerate(zip(items, ipas)):
            f32 = f"{out}/tmp.f32"
            subprocess.run([SPEAK, tf(ipa), f32] + extra, check=True, capture_output=True)
            y = librosa.resample(np.fromfile(f32, dtype="<f4"), orig_sr=48000, target_sr=16000)
            hyp = " ".join(s.text for s in asr.transcribe(y, language="fr", beam_size=1)[0])
            e, k = wer(it[0], hyp)
            rows.append(dict(ref=it[0], ipa=tf(ipa), hyp=hyp.strip(), errors=int(e), words=int(k), seconds=float(len(y) / 16000)))
        res[name] = rows
        e, k = sum(r["errors"] for r in rows), sum(r["words"] for r in rows)
        print(f"{name:22s} WER {100 * e / k:5.1f}%  ({e}/{k})  [{time.time() - t0:.0f}s]", flush=True)
    os.remove(f"{out}/tmp.f32")
    json.dump(res, open(f"{out}/results4.json", "w"), ensure_ascii=False, indent=1)
    base = np.array([r["errors"] for r in res["base"]])
    print("\nPaired change vs base (errors/sentence; negative = better):")
    for name, rows in res.items():
        if name == "base":
            continue
        d = np.array([r["errors"] for r in rows]) - base
        print(f"  {name:22s} {d.mean():+.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f}   better {int((d < 0).sum()):2d} / worse {int((d > 0).sum()):2d}")


if __name__ == "__main__":
    main()
