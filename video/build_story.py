"""The story-shaped short: act 1, the original CHIMERA explains its physics in its own voice (the 3D head, then the 2D
section with the engine's real pressure and airflow); act 2, the machine learning; act 3, the result.

usage: python video/build_story.py [preview T ...]
Needs data/video/story/clips.json (scripts/make_story_clips.py), data/video/short/clips.json (make_short_clips.py:
demo1, bodies, French), data/video/clips.json (speech to speech) and the vite dev server on 5174. Records with headless
Chromium (WebGL for the 3D head). Writes data/video/story/chimera_story_9x16.mp4 and chimera_story_4x5.mp4.
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(__file__))
from build_short import AMBER, BLUE, CHIMERA, GREEN, PINK, RED, SR, env, level, load  # noqa: E402

OUT = "data/video/story"
URL = "http://127.0.0.1:5174/short.html"


def main():
    K = json.load(open(f"{OUT}/clips.json"))["clips"]
    C = json.load(open("data/video/short/clips.json")); S = C["clips"]
    s2s = [c for c in json.load(open("data/video/clips.json"))["clips"] if c["kind"] == "s2s" and c["lang"] == "en"][0]
    scenes, audio = [], []
    t = 0.4

    def say(c, gap=0.15, lead=0.0, **s):
        nonlocal t
        y = level(load(c["wav"])); audio.append((t + lead, y))
        d = lead + len(y) / SR + gap
        sc = dict(t0=round(t, 3), t1=round(t + d, 3), audio0=lead, words=c["words"], body=c["body"], caption=True, **s)
        for k in ("x", "tele"):
            if k in c:
                sc[k] = c[k]
        scenes.append(sc); t += d

    def play(wav, gap=0.35, lead=0.2, **s):
        nonlocal t
        y = level(load(wav)); audio.append((t + lead, y))
        d = lead + len(y) / SR + gap
        scenes.append(dict(t0=round(t, 3), t1=round(t + d, 3), audio0=lead, env=env(y), **s)); t += d

    def hold(d, **s):
        nonlocal t
        scenes.append(dict(t0=round(t, 3), t1=round(t + d, 3), **s)); t += d

    v3 = dict(k=1.0, fx=500, fy=480)            # the 3D head, centred
    face = dict(k=1.0, fx=470, fy=600)
    whole = dict(k=0.9, fx=480, fy=620)
    mouth = dict(k=1.35, fx=590, fy=640)
    larynx = dict(k=1.4, fx=500, fy=700)
    BEFORE = dict(text="BEFORE", sub="original CHIMERA · hand-written rules", color=AMBER)
    AFTER = dict(text="AFTER", sub="learned movements · softer airway · AI polish", color=GREEN)
    # act 1: the physics, in the original voice
    say(K["e_hi"], cam=v3, d3=dict(a0=1.15, a1=0.62), sticker=dict(text="CHIMERA", sub="a voice made only of physics", color=BLUE))
    say(K["e_tract"], cam=v3, d3=dict(a0=0.62, a1=0.0, fadeTo2d=1.4), sticker=dict(text="VIRTUAL VOCAL TRACT", sub="the airway, simulated as a tube", color=BLUE))
    say(K["e_air"], cam=larynx, callouts=["larynx"], layers=dict(pressure=False, particles=True), sticker=dict(text="LUNGS → VOCAL FOLDS", sub="airflow sets the folds vibrating", color=AMBER))
    say(K["e_waves"], cam=whole, layers=dict(pressure=True, particles=True), sticker=dict(text="SOUND WAVES", sub="acoustic pressure in the airway", color=AMBER))
    say(K["e_shape"], cam=mouth, callouts=["tongue", "jaw", "lips"], layers=dict(pressure=True, particles=False))
    say(K["e_vowels"], cam=mouth, gap=0.3, layers=dict(pressure=True, particles=False), sticker=dict(text="SHAPE → VOWEL", sub="same source, different tube", color=BLUE))
    say(K["e_hiss"], cam=mouth, layers=dict(pressure=True, particles=True))
    say(K["e_s"], cam=mouth, gap=0.3, layers=dict(pressure=True, particles=True), sticker=dict(text="TURBULENCE", sub="air squeezed through a narrow gap", color=RED))
    say(K["e_rules"], cam=v3, d3=dict(a0=0.0, a1=0.62), sticker=dict(text="BEFORE", sub="movements from hand-written rules", color=AMBER))
    say(K["e_station"], lead=0.1, gap=0.45, cam=v3, d3=dict(a0=0.62, a1=0.75), sticker=BEFORE)
    # act 2: the machine learning (the new voice from here)
    say(K["n_torch"], cam=face, sticker=dict(text="PHYSICS + NEURAL NETWORK", sub="every step differentiable", color=GREEN))
    say(K["n_grad"], cam=face, sticker=dict(text="∂ sound / ∂ movement", color=RED))
    say(K["n_learn"], cam=mouth, callouts=["tongue", "lips"], sticker=dict(text="LEARNED", sub="from hours of real speech", color=GREEN))
    say(K["n_damp"], cam=face, plot="damp")
    say(K["n_polish"], cam=face, sticker=dict(text="AI POLISH", sub="a neural enhancer finishes the sound", color=GREEN))
    # act 3: the result
    say(K["n_now"], cam=v3, d3=dict(a0=0.3, a1=0.62), sticker=AFTER)
    say(K["e_station"], lead=0.1, gap=0.4, cam=v3, d3=dict(a0=0.62, a1=0.62), sticker=BEFORE)
    say(S["demo1"], lead=0.1, gap=0.5, cam=v3, d3=dict(a0=0.62, a1=0.8), sticker=AFTER)
    say(K["n_body"], cam=v3, d3=dict(a0=0.8, a1=0.9), sticker=dict(text="ADULT MALE", color=BLUE))
    say(S["body_female"], lead=0.1, cam=v3, d3=dict(a0=0.9, a1=1.0), sticker=dict(text="ADULT FEMALE", color=PINK))
    say(S["body_child"], lead=0.1, gap=0.3, cam=v3, d3=dict(a0=1.0, a1=1.1), sticker=dict(text="CHILD", color=AMBER))
    say(S["eng_fr"], lead=0.1, gap=0.4, cam=face, sticker=dict(text="BEFORE · FRENCH", sub="original CHIMERA", color=AMBER), translation="(And I speak French too.)")
    say(S["n_french"], gap=0.3, cam=face, sticker=dict(text="AFTER · FRENCH", sub="learned from French speech", color=GREEN), translation="(And I speak French too.)")
    say(K["n_repeat"], cam=face, sticker=dict(text="SPEECH → SPEECH", color=PINK))
    play(s2s["wav_real"], cam=face, sticker=dict(text="REAL PERSON", sub="never heard in training", color=PINK), text=s2s["text"], meter=PINK, body=dict(female=1, child=0))
    c = s2s; y = level(load(c["wav"])); audio.append((t + 0.2, y))
    scenes.append(dict(t0=round(t, 3), t1=round(t + 0.2 + len(y) / SR + 0.4, 3), x=c["x"], audio0=0.2, words=c["words"], caption=True,
                       body=dict(female=1, child=0), cam=face, sticker=dict(text="RE-SPOKEN BY THE PHYSICS", sub="movements read from the recording", color=GREEN)))
    t = scenes[-1]["t1"]
    say(K["n_end"], gap=0.3, cam=v3, d3=dict(a0=0.62, a1=1.2), sticker=dict(text="PHYSICS FIRST, AI ENHANCED", color=GREEN))
    hold(2.6, cam=face, end=True)
    total = t
    json.dump(dict(W=1080, H=1920, names=C["names"], scenes=scenes), open(f"{OUT}/timeline.json", "w"))
    rec = ["node", "tools/video-record.mjs", os.path.abspath(f"{OUT}/timeline.json")]
    envr = dict(os.environ, BROWSER="chromium")
    if len(sys.argv) > 1 and sys.argv[1] == "preview":
        for T in sys.argv[2:]:
            subprocess.run(rec + [os.path.abspath(f"{OUT}/preview_{T}.jpg"), URL, "30", T], cwd=CHIMERA, check=True, env=envr)
        return
    mix = np.zeros(int(total * SR) + SR, np.float32)
    for t0, y in audio:
        k = int(t0 * SR); mix[k:k + len(y)] += y
    sf.write(f"{OUT}/soundtrack.wav", mix[: int(total * SR)], SR)
    print(f"{len(scenes)} scenes, {total:.1f} s", flush=True)
    subprocess.run(rec + [os.path.abspath(f"{OUT}/frames.mp4"), URL, "30"], cwd=CHIMERA, check=True, env=envr)
    a = ["-i", f"{OUT}/frames.mp4", "-i", f"{OUT}/soundtrack.wav"]
    enc = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a, "-c:v", "copy", *enc, f"{OUT}/chimera_story_9x16.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a, "-vf", "crop=1080:1350:0:285", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", *enc,
                    f"{OUT}/chimera_story_4x5.mp4"], check=True)
    print(f"-> {OUT}/chimera_story_9x16.mp4, {OUT}/chimera_story_4x5.mp4")


if __name__ == "__main__":
    main()
