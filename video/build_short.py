"""The short vertical video (Instagram / LinkedIn): the CHIMERA head narrates its own story with the project's best
voice (male body, damped physics + enhancer), then shows what it can do. English.

usage: python video/build_short.py [preview T ...]
Needs data/video/short/clips.json (scripts/make_short_clips.py build), data/video/clips.json (speech-to-speech clips,
scripts/make_video_clips.py), the original engine's renders (make_short_clips.py: eng*), and the vite dev server on
5174 (third_party/chimera-vocal-synth). Writes data/video/short/chimera_short_9x16.mp4 (1080x1920) and
chimera_short_4x5.mp4 (1080x1350, the centre crop: everything that matters is drawn inside it).
Real recordings (the original engine, the real speaker) play with the head still.
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 24000
OUT = "data/video/short"
URL = "http://127.0.0.1:5174/short.html"
CHIMERA = "third_party/chimera-vocal-synth"
GREEN, AMBER, PINK, BLUE, RED = "#5be381", "#ffb340", "#ff73cf", "#4fb6f2", "#ff5d40"


def level(y, db=-19.0):
    y = y / (np.sqrt(np.mean(y[np.abs(y) > 0.02 * np.abs(y).max()] ** 2)) + 1e-9) * 10 ** (db / 20)
    pk = np.abs(y).max()
    return (y * (0.9 / pk) if pk > 0.9 else y).astype(np.float32)


def load(p):
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    return resample_poly(y, SR, sr).astype(np.float32) if sr != SR else y


def env(y):
    n = len(y) // 240
    e = np.sqrt((y[: n * 240].reshape(n, 240) ** 2).mean(1))
    return np.round(e / (e.max() + 1e-9), 3).tolist()


def main():
    C = json.load(open(f"{OUT}/clips.json")); K = C["clips"]
    S2S = [c for c in json.load(open("data/video/clips.json"))["clips"] if c["kind"] == "s2s" and c["lang"] == "en"]
    s2s = S2S[0]   # a woman, unseen in training: a different body from the narrator's
    scenes, audio = [], []
    t = 0.4

    def say(key, gap=0.12, lead=0.0, **s):
        """a narrated line: the head speaks it, captions word by word"""
        nonlocal t
        c = K[key]; y = level(load(c["wav"]))
        audio.append((t + lead, y))
        d = lead + len(y) / SR + gap
        scenes.append(dict(t0=round(t, 3), t1=round(t + d, 3), x=c["x"], audio0=lead, words=c["words"], body=c["body"], caption=True, **s))
        t += d

    def play(wav, gap=0.35, lead=0.2, **s):
        """a recording: the head stays still, a level meter instead of captions"""
        nonlocal t
        y = level(load(wav)); audio.append((t + lead, y))
        d = lead + len(y) / SR + gap
        scenes.append(dict(t0=round(t, 3), t1=round(t + d, 3), audio0=lead, env=env(y), **s))
        t += d

    def hold(d, **s):
        nonlocal t
        scenes.append(dict(t0=round(t, 3), t1=round(t + d, 3), **s)); t += d

    face = dict(k=1.0, fx=470, fy=600)
    mouth = dict(k=1.35, fx=590, fy=640)
    throat = dict(k=1.15, fx=520, fy=700)
    say("n_hi", cam=face, sticker=dict(text="PHYSICS + AI", color=GREEN))
    say("n_tract", cam=throat, callouts=["velum", "tongue", "lips", "larynx"])
    say("n_air", cam=throat, callouts=["larynx"])
    say("n_shape", cam=mouth, callouts=["tongue", "jaw", "lips"])
    say("n_origin", cam=face, sticker=dict(text="CHIMERA", sub="a real-time physical voice synthesizer", color=BLUE))
    say("n_rules", cam=face, sticker=dict(text="BEFORE", sub="movements from hand-written rules", color=AMBER))
    BEFORE = dict(text="BEFORE", sub="original CHIMERA · hand-written rules", color=AMBER)
    AFTER = dict(text="AFTER", sub="learned movements · softer airway · AI polish", color=GREEN)
    say("eng0", lead=0.15, gap=0.4, cam=mouth, sticker=BEFORE)
    say("n_torch", cam=face, sticker=dict(text="PHYSICS + NEURAL NETWORK", sub="every step differentiable", color=GREEN))
    say("n_grad", cam=face, sticker=dict(text="∂ sound / ∂ movement", color=RED))
    say("n_learn", cam=mouth, sticker=dict(text="LEARNED", sub="from hours of real speech", color=GREEN), callouts=["tongue", "lips"])
    say("n_damp", cam=face, plot="damp")
    say("n_now", cam=face, sticker=AFTER)
    say("demo0", lead=0.15, gap=0.5, cam=mouth, sticker=AFTER)
    say("eng1", lead=0.1, gap=0.4, cam=mouth, sticker=BEFORE)
    say("demo1", lead=0.1, gap=0.5, cam=mouth, sticker=AFTER)
    say("n_body", cam=face, sticker=dict(text="ADULT MALE", color=BLUE))
    say("body_female", lead=0.1, cam=face, sticker=dict(text="ADULT FEMALE", color=PINK))
    say("body_child", lead=0.1, gap=0.3, cam=face, sticker=dict(text="CHILD", color=AMBER))
    say("eng_fr", lead=0.1, gap=0.4, cam=face, sticker=dict(text="BEFORE · FRENCH", sub="original CHIMERA", color=AMBER), translation="(And I speak French too.)")
    say("n_french", gap=0.3, cam=face, sticker=dict(text="AFTER · FRENCH", sub="learned from French speech", color=GREEN), translation="(And I speak French too.)")
    say("n_repeat", cam=face, sticker=dict(text="SPEECH → SPEECH", color=PINK))
    play(s2s["wav_real"], cam=face, sticker=dict(text="REAL PERSON", sub="never heard in training", color=PINK), text=s2s["text"], meter=PINK, body=dict(female=1, child=0))
    c = s2s; y = level(load(c["wav"])); audio.append((t + 0.2, y))
    scenes.append(dict(t0=round(t, 3), t1=round(t + 0.2 + len(y) / SR + 0.4, 3), x=c["x"], audio0=0.2, words=c["words"], caption=True,
                       body=dict(female=1, child=0), cam=face, sticker=dict(text="RE-SPOKEN BY THE PHYSICS", sub="movements read from the recording", color=GREEN)))
    t = scenes[-1]["t1"]
    say("n_physics", cam=face, sticker=dict(text="PHYSICS FIRST, AI ENHANCED", color=GREEN))
    say("n_follow", gap=0.3, cam=face)
    hold(2.6, cam=face, end=True)
    total = t
    tl = dict(W=1080, H=1920, names=C["names"], scenes=scenes)
    json.dump(tl, open(f"{OUT}/timeline.json", "w"))
    rec = ["node", "tools/video-record.mjs", os.path.abspath(f"{OUT}/timeline.json")]
    if len(sys.argv) > 1 and sys.argv[1] == "preview":
        for T in sys.argv[2:]:
            subprocess.run(rec + [os.path.abspath(f"{OUT}/preview_{T}.jpg"), URL, "30", T], cwd=CHIMERA, check=True)
        return
    mix = np.zeros(int(total * SR) + SR, np.float32)
    for t0, y in audio:
        k = int(t0 * SR); mix[k:k + len(y)] += y
    sf.write(f"{OUT}/soundtrack.wav", mix[: int(total * SR)], SR)
    print(f"{len(scenes)} scenes, {total:.1f} s", flush=True)
    subprocess.run(rec + [os.path.abspath(f"{OUT}/frames.mp4"), URL, "30"], cwd=CHIMERA, check=True)
    a = ["-i", f"{OUT}/frames.mp4", "-i", f"{OUT}/soundtrack.wav"]
    enc = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a, "-c:v", "copy", *enc, f"{OUT}/chimera_short_9x16.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a, "-vf", "crop=1080:1350:0:285", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", *enc,
                    f"{OUT}/chimera_short_4x5.mp4"], check=True)
    print(f"-> {OUT}/chimera_short_9x16.mp4, {OUT}/chimera_short_4x5.mp4")


if __name__ == "__main__":
    main()
