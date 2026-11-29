"""No-learning TTS baseline: text -> espeak IPA -> CHIMERA planner + FDTD voice -> Whisper WER.

usage: python scripts/tts_baseline.py [n_sentences] [out_dir]
Test sentences come from the downloaded corpora (data/corpora): English from LibriTTS-R, French from MLS.
Floors: Whisper's WER on the real recordings of (some of) the same sentences.
"""
import glob
import os
import random
import re
import subprocess
import sys
import time

import espeakng_loader
import librosa
import numpy as np

os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = espeakng_loader.get_library_path()
os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
from faster_whisper import WhisperModel  # noqa: E402
from phonemizer import phonemize  # noqa: E402

CLI = "./third_party/chimera-vocal-synth/target/release/chimera"
LANG = {"fr": "fr-fr", "en": "en-us"}


def norm(t):
    t = t.lower().replace("’", "'").replace("-", " ")
    return re.sub(r"[^\w' ]+", " ", t).split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return int(d[len(h)]), len(r)


def to_ipa(text, lang):
    ipa = phonemize(text, language=LANG[lang], backend="espeak", strip=True, preserve_punctuation=True, with_stress=True)
    ipa = re.sub(r"[,;:.!?…]+", " / ", ipa)
    return re.sub(r"[-_‿]", "", ipa).strip(" /")


def sentences(lang, n, seed=0):
    rng = random.Random(seed)
    out = []
    if lang == "en":
        for f in glob.glob("data/corpora/libritts_r_male/*/*/*.normalized.txt"):
            t = open(f).read().strip()
            if 6 <= len(t.split()) <= 14:
                out.append((t, f.replace(".normalized.txt", ".wav")))
    else:
        for spk in (open("data/corpora/mls_french_male/speakers.txt").read().split("\n")):
            s = spk.split("\t")[0]
            for line in open("data/corpora/mls_fr_raw/data/mls_french/dev/transcripts.txt"):
                uid, txt = line.rstrip("\n").split("\t")
                if uid.startswith(s + "_"):
                    w = txt.split()
                    out.append((" ".join(w[:10]), f"data/corpora/mls_french_male/{uid}.flac", txt))
    rng.shuffle(out)
    return out[:n]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/tts_baseline"
    os.makedirs(out_dir, exist_ok=True)
    asr = WhisperModel("small", device="cpu", compute_type="int8")
    transcribe = lambda y, lang: " ".join(s.text for s in asr.transcribe(y, language=lang, beam_size=1)[0])
    for lang in ("en", "fr"):
        items = sentences(lang, n)
        errs = toks = 0
        ferrs = ftoks = 0
        rows = []
        t0 = time.time()
        for i, it in enumerate(items):
            text = it[0]
            ipa = to_ipa(text, lang)
            wav = f"{out_dir}/{lang}_{i:02d}"
            r = subprocess.run([CLI, "render", "speech", wav, ipa, "male"], capture_output=True, text=True)
            y, _ = librosa.load(wav + ".wav", sr=16000)
            hyp = transcribe(y, lang)
            e, k = wer(text, hyp)
            errs += e; toks += k
            rows.append((text, ipa, hyp, e, k))
            if i < 6:  # floor: Whisper on the real recording
                ref_full = it[2] if lang == "fr" else text
                real, _ = librosa.load(it[1], sr=16000)
                fe, fk = wer(ref_full, transcribe(real, lang))
                ferrs += fe; ftoks += fk
        print(f"\n=== {lang.upper()}  ({len(items)} sentences, {time.time() - t0:.0f}s)")
        print(f"Whisper on REAL recordings (floor, {min(6, len(items))} utterances): WER {100 * ferrs / max(ftoks, 1):.1f}%")
        print(f"Whisper on BASELINE synthesis: WER {100 * errs / toks:.1f}%  ({errs} errors / {toks} words)")
        for text, ipa, hyp, e, k in rows[:5]:
            print(f"   REF: {text}\n   IPA: {ipa}\n   HYP: {hyp.strip()}   [{e}/{k}]")
        with open(f"{out_dir}/{lang}_results.tsv", "w") as f:
            for text, ipa, hyp, e, k in rows:
                f.write(f"{e}\t{k}\t{text}\t{ipa}\t{hyp.strip()}\n")


if __name__ == "__main__":
    main()
