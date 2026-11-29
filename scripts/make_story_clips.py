"""Clips for the story-shaped short (physics first, then the machine learning): act 1 spoken by the original CHIMERA with
its own physics telemetry (exporter dump_tele: pressure, airflow, glottis at 30 fps), acts 2-3 by the torch stack.

usage: python scripts/make_story_clips.py        -> data/video/story/clips.json
The engine's clips: <OUT>/<key>.wav (24 kHz) and the telemetry served by the vite app at /story/<key>.tele
(third_party/chimera-vocal-synth/public/story/). The torch lines go through app.neural.Neural.speak with the NEURAL_*
env overrides (the video's stack). Word timings: Whisper word timestamps matched to the text (make_short_clips.asr_words).
Reuses data/video/short/clips.json for the original/new demos, the bodies and French, and data/video/clips.json for
speech to speech.
"""
import json
import os
import subprocess

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

OUT = "data/video/story"
PUB = "third_party/chimera-vocal-synth/public/story"
SR = 24000
# act 1: the original engine. (key, text shown, IPA or None = from the text)
ENGINE = [
    ("e_hi", "Hi! I am Chimera, a voice made only of physics.", None),
    ("e_tract", "Inside me, there is a virtual vocal tract.", None),
    ("e_air", "Air from my lungs makes my vocal folds vibrate.", None),
    ("e_waves", "Sound waves travel and bounce in my throat and mouth.", None),
    ("e_shape", "My tongue, jaw and lips change the shape, and the shape makes the vowel.", None),
    ("e_vowels", "Aah… Eee… Ooo…", "ˈɑːːː / ˈiːːː / ˈuːːː"),
    ("e_hiss", "Squeeze the air and it hisses.", None),
    ("e_s", "Sss…", "sːːːː"),
    ("e_rules", "But my movements were written by hand. Listen.", None),
    ("e_station", "Could you tell me the way to the station, please?", None),
]
# acts 2-3: the torch stack
NEURAL = [
    ("n_torch", "So we connected my physics to a neural network."),
    ("n_grad", "Now every part of me can learn."),
    ("n_learn", "It learned how to move my tongue and lips, from real speech."),
    ("n_damp", "We softened my airway, so I sound less metallic."),
    ("n_polish", "And an AI polishes the final sound."),
    ("n_now", "Listen to me now."),
    ("n_body", "I can change my body."),
    ("n_repeat", "And I can repeat what a real person says."),
    ("n_end", "Physics first, enhanced by AI. Follow for more!"),
]


def main():
    from faster_whisper import WhisperModel
    from make_short_clips import asr_words, norm, speak
    from tts_baseline import to_ipa
    os.makedirs(OUT, exist_ok=True); os.makedirs(PUB, exist_ok=True)
    asr = WhisperModel("base", device="cpu", compute_type="int8")
    clips = {}
    jp, dd = f"{OUT}/engine_jobs.jsonl", f"{OUT}/engine_tele"
    with open(jp, "w") as f:
        for k, t, ipa in ENGINE:
            f.write(json.dumps({"name": k, "ipa": ipa or to_ipa(t, "en"), "params": {}}, ensure_ascii=False) + "\n")
    subprocess.run(["./exporter/target/release/dump_tele", jp, dd, "30"], check=True)
    for k, t, ipa in ENGINE:
        y = resample_poly(np.fromfile(f"{dd}/{k}.f32", dtype="<f4"), 1, 2).astype(np.float32)
        p = f"{OUT}/{k}.wav"; sf.write(p, norm(y), SR)
        os.replace(f"{dd}/{k}.tele", f"{PUB}/{k}.tele")
        if ipa:  # held sounds: the whole text over the sound
            ws = t.split(); on = np.flatnonzero(np.abs(y) > 0.05 * np.abs(y).max()); a0, a1 = on[0] / SR, on[-1] / SR
            words = [dict(word=w, t0=round(a0 + (a1 - a0) * i / len(ws), 3), t1=round(a0 + (a1 - a0) * (i + 1) / len(ws), 3)) for i, w in enumerate(ws)]
        else:
            words = asr_words(asr, y, t, "en")
        clips[k] = dict(wav=p, text=t, lang="en", seconds=len(y) / SR, words=words, tele=f"/story/{k}.tele", body={"female": 0.0, "child": 0.0})
        print(k, f"{len(y) / SR:.1f}s", flush=True)
    from diff_chimera.app.neural import Neural
    N = Neural()
    for k, t in NEURAL:
        y, r = speak(N, t, "male")
        p = f"{OUT}/{k}.wav"; sf.write(p, norm(y), SR)
        clips[k] = dict(wav=p, text=t, lang="en", seconds=len(y) / SR, words=asr_words(asr, y, t, "en"), x=r["frames"]["x"], body={"female": 0.0, "child": 0.0})
        print(k, f"{len(y) / SR:.1f}s", flush=True)
    from diff_chimera.geomnet import ENGINE_NAMES
    json.dump(dict(names=ENGINE_NAMES, clips=clips), open(f"{OUT}/clips.json", "w"))
    print(f"-> {OUT}/clips.json")


if __name__ == "__main__":
    main()
