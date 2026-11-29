"""Assemble the explainer video: timeline (scenes) + soundtrack from data/video/clips.json, frames drawn by the original
CHIMERA head (third_party/chimera-vocal-synth/video.html, tools/video-record.mjs), muxed with ffmpeg.

usage: python video/build.py [preview T ...]     (needs the vite dev server: cd third_party/chimera-vocal-synth && npx vite --port 5174)
  no argument: data/video/chimera_explainer.mp4;   preview T ...: one JPEG per time T in data/video/preview_T.jpg
Shows text to speech and speech to speech only (imitation is not good enough yet).
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 24000
OUT = "data/video"
URL = "http://127.0.0.1:5174/video.html"
CHIMERA = "third_party/chimera-vocal-synth"
LEAD, TAIL = 0.7, 1.0
TTS_ACC, S2S_ACC = "#4fb6f2", "#ff73cf"


def level(y, db=-20.0):
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 10 ** (db / 20)
    pk = np.abs(y).max()
    return (y * (0.9 / pk) if pk > 0.9 else y).astype(np.float32)


def main():
    C = json.load(open(f"{OUT}/clips.json"))
    tts = [c for c in C["clips"] if c["kind"] == "tts"]; s2s = [c for c in C["clips"] if c["kind"] == "s2s"]
    scenes, audio = [], []
    t = 0.0

    def add(d, **s):
        nonlocal t
        scenes.append(dict(t0=round(t, 3), t1=round(t + d, 3), **s)); t += d

    def clip(c, wav, **s):
        y, sr = sf.read(wav, dtype="float32")
        if sr != SR:
            y = resample_poly(y, SR, sr).astype(np.float32)
        audio.append((t + LEAD, level(y)))
        add(LEAD + len(y) / SR + TAIL, type="clip", x=c["x"], audio0=LEAD, words=c["words"], text=c["text"], lang=c["lang"], **s)

    add(6.5, type="title", kicker="DIFF-CHIMERA", heading="A voice made of physics",
        lines=["A vocal tract simulator, rebuilt in PyTorch, that learned to speak French and English from recordings."])
    add(13, type="cards", kicker="THE IDEA", heading="Speech is air in a tube",
        lines=["• Lungs push air through the vibrating vocal folds; the tongue, jaw, lips and soft palate shape the tube it rings in.",
               "• CHIMERA simulates that tube in real time. Its physics is rewritten here in PyTorch, so every step is differentiable.",
               "• A network learns to move the articulators from real speech. The sound comes out of the physics, not out of the network."])
    add(15, type="diagram", heading="How it speaks",
        lines=["The physics alone sounds clean but synthetic. A small enhancer, trained on real recordings and their physics re-synthesis, restores the fine spectral detail."])
    add(7, type="cards", kicker="DEMO 1", heading="Text → speech",
        lines=["Text becomes phonemes; a planner trained on aligned French and English speech turns them into articulator trajectories, 100 per second; the physics makes the sound.",
               "", "The head moves exactly as the simulation did."])
    order = [(tts[4], "Physics only", "The raw simulation: no neural network touches the sound."),
             (tts[1], "Physics + enhancer", "The same physics, then the enhancer on its spectrum."),
             (tts[0], "Physics + enhancer", None), (tts[2], "Physics + enhancer", None), (tts[3], "Physics + enhancer", None)]
    for c, tag, note in order:
        clip(c, c["wav"], section="TEXT → SPEECH", tag=tag, note=note, accent=TTS_ACC, body={"female": 0, "child": 0})
    add(7, type="cards", kicker="DEMO 2", heading="Speech → speech",
        lines=["A voice autoencoder listens to a speaker it never saw in training and infers the articulator movements and the voice source; the same physics speaks them again.",
               "", "First the original recording, then the physics."])
    for c in s2s:
        b = {"female": 1.0 if c.get("gender") == "F" else 0.0, "child": 0.0}
        clip(c, c["wav_real"], section="SPEECH → SPEECH", tag="Original recording", note="The head shows the articulation the autoencoder reads from it.", accent=S2S_ACC, body=b)
        clip(c, c["wav"], section="SPEECH → SPEECH", tag="Re-spoken by the physics", note="Articulators and source from the recording, then the physics and the enhancer.", accent=S2S_ACC, body=b)
    add(11, type="outro", kicker="WHERE IT STANDS", heading="Physics first",
        lines=["• Every sound is simulated: lungs, folds, airway. The network only plans the movements and polishes the spectrum.",
               "• Airway losses fitted to real formant bandwidths, against the metallic ring.",
               "• Next: crisper articulation and prosody, then imitating a voice from a short recording."])
    add(3.5, type="title", heading="CHIMERA", kicker="DIFF-CHIMERA")
    total = t
    tl = dict(W=1920, H=1080, names=C["names"], scenes=scenes)
    json.dump(tl, open(f"{OUT}/timeline.json", "w"))
    rec = ["node", "tools/video-record.mjs", os.path.abspath(f"{OUT}/timeline.json")]
    if len(sys.argv) > 1 and sys.argv[1] == "preview":
        for T in sys.argv[2:]:
            subprocess.run(rec + [os.path.abspath(f"{OUT}/preview_{T}.jpg"), URL, "30", T], cwd=CHIMERA, check=True)
        return
    mix = np.zeros(int(total * SR) + SR, np.float32)
    for t0, y in audio:
        k = int(t0 * SR); mix[k:k + len(y)] += y
    sf.write(f"{OUT}/soundtrack.wav", mix, SR)
    print(f"{len(scenes)} scenes, {total:.1f} s", flush=True)
    subprocess.run(rec + [os.path.abspath(f"{OUT}/frames.mp4"), URL, "30"], cwd=CHIMERA, check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{OUT}/frames.mp4", "-i", f"{OUT}/soundtrack.wav", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", f"{OUT}/chimera_explainer.mp4"], check=True)
    print(f"-> {OUT}/chimera_explainer.mp4")


if __name__ == "__main__":
    main()
