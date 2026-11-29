"""The project page (GitHub Pages): listening examples rendered with the released models.

usage: python scripts/make_site.py            -> site/ (index.html, audio/*.mp3, media/)
Publish: the contents of site/ go on the gh-pages branch (see scripts/publish_site.sh).
Stack: the planner with a style input (planner_stageC_sB), damped physics, the knobs voice autoencoder's enhancer
(enhancer_k2s, zmean_k2s); set through the NEURAL_* overrides below. Needs the exporter build (the original engine).
Speech to speech: the clips of scripts/make_video_clips.py (data/video/clips.json: unseen MLS and LibriTTS-R speakers,
CC BY 4.0). Singing: data/sing/daisy (scripts/sing.py; "Daisy Bell", 1892, public domain). Video: the short.
"""
import base64
import io
import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault("NEURAL_PLANNER", "data/planner_stageC_sB.pt")
os.environ.setdefault("NEURAL_ENHANCER", "data/enhancer_k2s.pt")
os.environ.setdefault("NEURAL_VOICE_AE", "data/voice_ae_real_knobs2sing.pt")
os.environ.setdefault("NEURAL_PAIRS", "data/enh/zmean_k2s.npz")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 24000
SITE = "site"
TEMPLATE = "scripts/site/index.template.html"
TTS = {
    "en": ["The physics of the human voice is fascinating.",
           "Could you tell me the way to the station, please?",
           "Every sound I make comes from air moving through a virtual throat."],
    "fr": ["Bonjour, je suis une voix entièrement simulée par la physique.",
           "La physique de la voix humaine est fascinante.",
           "Il fait beau aujourd'hui, allons nous promener."],
}
BODIES = [("Adult male", 0.0, 0.0), ("Adult female", 1.0, 0.0), ("Child", 0.0, 1.0)]
BODY_TEXT = "I can change my body, from a man to a woman to a child."


def level(y, db=-20.0):
    act = y[np.abs(y) > 0.02 * (np.abs(y).max() + 1e-9)]
    y = y / (np.sqrt(np.mean(act ** 2)) + 1e-9) * 10 ** (db / 20) if len(act) else y
    pk = np.abs(y).max()
    return (y * 0.95 / pk if pk > 0.95 else y).astype(np.float32)


def write(name, y, sr=SR):
    """level, MP3 (mono 96 kb/s), waveform peaks for the player"""
    y = level(y.astype(np.float32))
    tmp = f"{SITE}/audio/{name}.wav"; sf.write(tmp, y, sr)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-ac", "1", "-c:a", "libmp3lame", "-b:a", "96k", f"{SITE}/audio/{name}.mp3"], check=True)
    os.remove(tmp)
    n = 96; k = max(1, len(y) // n)
    pk = np.array([np.abs(y[i * k:(i + 1) * k]).max() if i * k < len(y) else 0 for i in range(n)])
    return dict(src=f"audio/{name}.mp3", peaks=np.round(pk / (pk.max() + 1e-9), 2).tolist(), seconds=round(len(y) / sr, 2))


def main():
    from diff_chimera.app.neural import Neural
    from tts_baseline import to_ipa
    if os.path.exists(SITE):
        shutil.rmtree(SITE)
    os.makedirs(f"{SITE}/audio"); os.makedirs(f"{SITE}/media")
    N = Neural()

    def say(text, lang, enhance=True, female=0.0, child=0.0):
        r = N.speak(dict(text=text, lang=lang, body={"female": female, "child": child}, enhance=enhance, strength=1.0))
        return sf.read(io.BytesIO(base64.b64decode(r["wav"])), dtype="float32")[0]

    # the original engine on the same sentences
    jobs = [(f"{l}{i}", t, l) for l, ts in TTS.items() for i, t in enumerate(ts)]
    jp, dd = f"{SITE}/engine_jobs.jsonl", f"{SITE}/engine"
    with open(jp, "w") as f:
        for k, t, l in jobs:
            f.write(json.dumps({"name": k, "ipa": to_ipa(t, l), "params": {}}, ensure_ascii=False) + "\n")
    subprocess.run(["./exporter/target/release/dump_speech", jp, dd], check=True, capture_output=True)
    data = dict(tts=[], bodies=[], s2s=[], singing=[])
    for k, t, l in jobs:
        eng = resample_poly(np.fromfile(f"{dd}/{k}.f32", dtype="<f4"), 1, 2).astype(np.float32)
        data["tts"].append(dict(lang=l, text=t, clips=[dict(label="Original CHIMERA", tag="rules", **write(f"{k}_original", eng)),
                                                        dict(label="Learned physics", tag="physics", **write(f"{k}_physics", say(t, l, enhance=False))),
                                                        dict(label="+ AI polish", tag="ours", **write(f"{k}_ours", say(t, l)))]))
        print("tts", k, flush=True)
    shutil.rmtree(dd); os.remove(jp)
    for i, (lab, fe, ch) in enumerate(BODIES):
        data["bodies"].append(dict(label=lab, **write(f"body{i}", say(BODY_TEXT, "en", female=fe, child=ch))))
    data["body_text"] = BODY_TEXT
    # speech to speech (unseen speakers)
    corpus = {"mls": ("Multilingual LibriSpeech", "https://www.openslr.org/94/"), "ltts": ("LibriTTS-R", "https://www.openslr.org/141/")}
    for j, c in enumerate(x for x in json.load(open("data/video/clips.json"))["clips"] if x["kind"] == "s2s"):
        cn, url = corpus[c["speaker"].split("_")[0]]
        spk = c["speaker"].split("_")[1]
        real, sr = sf.read(c["wav_real"], dtype="float32"); ours, sr2 = sf.read(c["wav"], dtype="float32")
        data["s2s"].append(dict(lang=c["lang"], text=c["text"], credit=f"{cn}, speaker {spk} (CC BY 4.0)", url=url,
                                clips=[dict(label="Real recording", tag="real", **write(f"s2s{j}_real", real, sr)),
                                       dict(label="Re-spoken by the physics", tag="ours", **write(f"s2s{j}_ours", ours, sr2))]))
    # singing
    cut = int(20 * SR)
    for lab, tag, f in (("Original CHIMERA", "rules", "data/sing/daisy/original.wav"), ("Learned physics + AI polish", "ours", "data/sing/daisy/ours_sung_singenh.wav")):
        y, sr = sf.read(f, dtype="float32")
        data["singing"].append(dict(label=lab, tag=tag, **write(f"daisy_{tag}", y[: int(20 * sr)], sr)))
    # media
    shutil.copy("docs/figures/head.png", f"{SITE}/media/head.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "data/video/short/chimera_short_9x16.mp4", "-vf", "scale=720:-2", "-c:v", "libx264",
                    "-crf", "27", "-preset", "slow", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                    f"{SITE}/media/chimera_short.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "6", "-i", f"{SITE}/media/chimera_short.mp4", "-frames:v", "1", "-q:v", "3", f"{SITE}/media/poster.jpg"], check=True)
    html = open(TEMPLATE).read().replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
    open(f"{SITE}/index.html", "w").write(html)
    open(f"{SITE}/.nojekyll", "w").close()
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(SITE) for f in fs)
    print(f"-> {SITE}/index.html ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
