"""Compare narration stacks through the UI's own path (app.neural.Neural.speak), one stack per process.

usage: python scripts/narration_compare.py run <tag>      (stack from the NEURAL_* env overrides; writes data/examples/narration/<tag>/)
       python scripts/narration_compare.py reel <tag> ...  (data/examples/narration/reel.wav: per line, beeps n = the n-th tag)
run: the short video's narration lines plus the held-out sentences of tts_baseline (40 French, 20 English), male voice,
enhancer 100 %; prints WER (Whisper base, greedy) per language on the held-out sentences.
"""
import base64
import io
import os
import re
import sys

import numpy as np
import soundfile as sf

SR = 24000
OUT = "data/examples/narration"
norm = lambda y: (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)


def run(tag):
    from diff_chimera.app.neural import Neural
    from faster_whisper import WhisperModel
    from make_short_clips import SCRIPT
    from scipy.signal import resample_poly
    from tts_baseline import sentences, wer
    d = f"{OUT}/{tag}"; os.makedirs(d, exist_ok=True)
    N = Neural(); asr = WhisperModel("base", device="cpu", compute_type="int8")

    def say(text, lang):
        r = N.speak(dict(text=text, lang=lang, body={"female": 0.0, "child": 0.0}, enhance=True, strength=1.0))
        return sf.read(io.BytesIO(base64.b64decode(r["wav"])), dtype="float32")[0]
    for sid, text in SCRIPT:
        sf.write(f"{d}/n_{sid}.wav", norm(say(text, "fr" if sid == "french" else "en")), SR)
    for lang, n in (("fr", 40), ("en", 20)):
        e = k = 0
        for i, (tx, *_) in enumerate(sentences(lang, n)):
            y = say(tx, lang)
            if i < 3:
                sf.write(f"{d}/{lang}{i}.wav", norm(y), SR)
            hyp = " ".join(s.text for s in asr.transcribe(resample_poly(norm(y), 2, 3).astype(np.float32), language=lang, beam_size=1)[0])
            f = (lambda s: re.sub(r"[^a-z' ]", " ", s.lower())) if lang == "en" else (lambda s: s)
            ee, kk = wer(f(tx), f(hyp)); e += ee; k += kk
        print(f"{tag} {lang} WER {100 * e / k:.1f}%", flush=True)


def reel(tags):
    def beeps(n):
        tt = np.arange(int(0.08 * SR)) / SR; bb = (0.25 * np.sin(2 * np.pi * 880 * tt)).astype(np.float32)
        return np.concatenate(sum([[bb, np.zeros(int(0.08 * SR), np.float32)] for _ in range(n)], []))
    gap = np.zeros(int(0.35 * SR), np.float32); out = []
    for name in ("n_hi", "n_learn", "n_damp", "n_french", "en0", "fr0"):
        for i, t in enumerate(tags):
            out += [beeps(i + 1), gap, sf.read(f"{OUT}/{t}/{name}.wav", dtype="float32")[0], gap]
        out.append(np.zeros(SR, np.float32))
    sf.write(f"{OUT}/reel.wav", np.concatenate(out), SR)
    print(f"-> {OUT}/reel.wav (beeps: " + ", ".join(f"{i + 1} {t}" for i, t in enumerate(tags)) + ")")


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "run" else reel(sys.argv[2:])
