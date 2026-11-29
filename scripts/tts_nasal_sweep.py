"""Does a larger velum port for nasal vowels improve French intelligibility? (Whisper WER, paired by sentence)

usage: python scripts/tts_nasal_sweep.py [n_sentences] [ports comma-separated]
"""
import os
import re
import subprocess
import sys
import time

import librosa
import numpy as np

from tts_baseline import sentences, to_ipa, wer
from faster_whisper import WhisperModel

SPEAK = "./exporter/target/release/speak"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    ports = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0.3,0.5,0.8,1.1").split(",")]
    out = "data/tts_nasal"; os.makedirs(out, exist_ok=True)
    asr = WhisperModel("small", device="cpu", compute_type="int8")
    items = sentences("fr", n)
    ipas = [to_ipa(it[0], "fr") for it in items]
    nas = [len(re.findall("[ɑɛɔœ]̃", p)) for p in ipas]
    res = {}
    for port in ports:
        t0 = time.time(); errs = []
        for i, (it, ipa) in enumerate(zip(items, ipas)):
            f32 = f"{out}/p{port}_{i:02d}.f32"
            subprocess.run([SPEAK, ipa, f32, "--nasal-port", str(port)], check=True)
            y = np.fromfile(f32, dtype="<f4")
            y16 = librosa.resample(y, orig_sr=48000, target_sr=16000)
            hyp = " ".join(s.text for s in asr.transcribe(y16, language="fr", beam_size=1)[0])
            errs.append(wer(it[0], hyp)); os.remove(f32)
        res[port] = errs
        e, k = sum(x[0] for x in errs), sum(x[1] for x in errs)
        print(f"nasal port {port:.1f} cm2: WER {100 * e / k:5.1f}%  ({e}/{k})   [{time.time() - t0:.0f}s]", flush=True)
    base = res[ports[0]]
    print(f"\nPaired change vs port {ports[0]} (per-sentence errors, negative = fewer errors):")
    for port in ports[1:]:
        d = np.array([a[0] - b[0] for a, b in zip(res[port], base)])
        print(f"  {port:.1f}: mean {d.mean():+.2f} errors/sentence, better in {(d < 0).sum()}, worse in {(d > 0).sum()}, equal {(d == 0).sum()}; std err {d.std(ddof=1) / np.sqrt(len(d)):.2f}")
    print("\nBy nasal-vowel count (WER %):")
    for lo, hi, name in ((0, 1, "0-1 nasal"), (2, 3, "2-3 nasal"), (4, 99, "4+ nasal")):
        idx = [i for i, c in enumerate(nas) if lo <= c <= hi]
        if idx:
            print(f"  {name:10s} (n={len(idx):2d}): " + "  ".join(f"{p:.1f}: {100 * sum(res[p][i][0] for i in idx) / sum(res[p][i][1] for i in idx):4.1f}" for p in ports))


if __name__ == "__main__":
    main()
