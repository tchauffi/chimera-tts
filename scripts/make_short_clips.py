"""Narration and demo clips for the short vertical video (the head narrates its own story, in English).

usage: python scripts/make_short_clips.py voices    candidate narrator voices: WER (Whisper base) on the script,
                                                     data/video/short/voices_reel.wav (beeps 1..n, two lines each)
       python scripts/make_short_clips.py build [voice]   narration + demos -> data/video/short/clips.json
All speech goes through the UI's path (app.neural.Neural.speak: stage C planner, damped physics, enhancer 100 %).
"""
import base64
import io
import json
import os
import re
import sys

import numpy as np
import soundfile as sf

OUT = "data/video/short"
SR = 24000
# narration: (id, text)
SCRIPT = [
    ("hi", "Hi! I am made of physics, enhanced by AI."),
    ("tract", "My body is a virtual vocal tract."),
    ("air", "Air from my lungs makes my vocal folds vibrate."),
    ("shape", "My tongue, jaw and lips shape the sound."),
    ("origin", "My name is Chimera. I began as a voice synthesizer."),
    ("rules", "My moves were set by hand rules. Listen."),
    ("torch", "So we gave my physics to a neural network."),
    ("grad", "Now every part of me can learn."),
    ("learn", "A neural network learned to move my tongue and lips, from real speech."),
    ("damp", "We also softened my airway, so I sound less metallic."),
    ("now", "Listen to me now."),
    ("body", "I can change my body."),
    ("french", "Et je parle aussi français."),
    ("repeat", "And I can repeat what a real person says."),
    ("physics", "So I am made of physics, enhanced by AI."),
    ("follow", "Follow for more!"),
]
VOICES = {  # name: (female, child, f0 or None)
    "male": (0.0, 0.0, None),
    "male_high": (0.0, 0.0, 128.0),
    "female": (1.0, 0.0, None),
    "mf50": (0.5, 0.0, None),
    "male_f30": (0.3, 0.0, None),
}


def norm(y):
    return (y / (np.abs(y).max() + 1e-9) * 0.7).astype(np.float32)


def speak(N, text, voice, lang="en", enhance=True):
    fe, ch, f0 = VOICES[voice] if isinstance(voice, str) else voice
    req = dict(text=text, lang=lang, body={"female": fe, "child": ch}, enhance=enhance, strength=1.0)
    if f0:
        req["f0"] = f0
    r = N.speak(req)
    y, sr = sf.read(io.BytesIO(base64.b64decode(r["wav"])), dtype="float32")
    return y, r


def clean(s):
    return re.sub(r"[^a-z' ]", " ", s.lower().replace("chimera", "kimera"))


def voices():
    from diff_chimera.app.neural import Neural
    from faster_whisper import WhisperModel
    from tts_baseline import wer
    os.makedirs(OUT, exist_ok=True)
    N = Neural(); asr = WhisperModel("base", device="cpu", compute_type="int8")
    from scipy.signal import resample_poly
    reel, res = [], {}
    beep = lambda n: np.concatenate(sum([[(0.25 * np.sin(2 * np.pi * 880 * np.arange(int(0.08 * SR)) / SR)).astype(np.float32), np.zeros(int(0.08 * SR), np.float32)] for _ in range(n)], []))
    for vi, v in enumerate(VOICES):
        e = k = 0; ys = []
        for sid, text in SCRIPT:
            lang = "fr" if sid == "french" else "en"
            y, _ = speak(N, text, v, lang)
            hyp = " ".join(s.text for s in asr.transcribe(resample_poly(norm(y), 2, 3).astype(np.float32), language=lang, beam_size=1)[0])
            ee, kk = wer(clean(text), clean(hyp)) if lang == "en" else wer(text.lower(), hyp.lower()); e += ee; k += kk
            ys.append(y)
        res[v] = 100 * e / k
        print(f"{v:10s} WER {res[v]:5.1f}%", flush=True)
        reel += [beep(vi + 1), np.zeros(int(0.3 * SR), np.float32)]
        for y in (ys[0], ys[8]):
            reel += [norm(y), np.zeros(int(0.4 * SR), np.float32)]
        reel.append(np.zeros(SR, np.float32))
    sf.write(f"{OUT}/voices_reel.wav", np.concatenate(reel), SR)
    json.dump(res, open(f"{OUT}/voices.json", "w"))
    print(f"-> {OUT}/voices_reel.wav  order: {list(VOICES)}")


def asr_words(asr, y, text, lang):
    """word timings for the script's words: Whisper word timestamps on our audio, matched to the script (difflib);
    words Whisper missed get times spread by length between their matched neighbours"""
    import difflib
    from scipy.signal import resample_poly
    segs = asr.transcribe(resample_poly(norm(y), 2, 3).astype(np.float32), language=lang, beam_size=5, word_timestamps=True)[0]
    hw = [w for sg in segs for w in sg.words]
    key = lambda w: re.sub(r"[^\w']", "", w.lower())
    ws = text.split()
    sm = difflib.SequenceMatcher(a=[key(w) for w in ws], b=[key(w.word) for w in hw], autojunk=False)
    t = [None] * len(ws)
    for a, b, n in sm.get_matching_blocks():
        for i in range(n):
            t[a + i] = (hw[b + i].start, hw[b + i].end)
    start = hw[0].start if hw else 0.1; end = hw[-1].end if hw else len(y) / SR - 0.2
    i = 0
    while i < len(ws):
        if t[i] is None:
            j = i
            while j < len(ws) and t[j] is None:
                j += 1
            a0 = t[i - 1][1] if i > 0 else start; a1 = t[j][0] if j < len(ws) else end
            L = [len(w) + 1 for w in ws[i:j]]; c = a0
            for k in range(i, j):
                d = (a1 - a0) * L[k - i] / sum(L); t[k] = (c, c + d); c += d
            i = j
        else:
            i += 1
    return [dict(word=w, t0=round(a, 3), t1=round(b, 3)) for w, (a, b) in zip(ws, t)]


def build(voice):
    from diff_chimera.app.neural import Neural
    os.makedirs(OUT, exist_ok=True)
    N = Neural(); clips = {}
    from diff_chimera.geomnet import ENGINE_NAMES
    from faster_whisper import WhisperModel
    asr = WhisperModel("base", device="cpu", compute_type="int8")

    def put(key, y, r, text, lang, body):
        p = f"{OUT}/{key}.wav"; sf.write(p, norm(y), SR)
        clips[key] = dict(wav=p, text=text, lang=lang, seconds=len(y) / SR, words=asr_words(asr, y, text, lang), x=r["frames"]["x"], body=body)

    fe, ch, _ = VOICES[voice]
    for sid, text in SCRIPT:
        lang = "fr" if sid == "french" else "en"
        y, r = speak(N, text, voice, lang); put(f"n_{sid}", y, r, text, lang, {"female": fe, "child": ch})
        print(sid, f"{len(y) / SR:.1f}s", flush=True)
    for nm, b in (("female", (1.0, 0.0, None)), ("child", (0.0, 1.0, None))):
        y, r = speak(N, "I can change my body.", b); put(f"body_{nm}", y, r, "I can change my body.", "en", {"female": b[0], "child": b[1]})
    for i, t in enumerate(("The physics of the human voice is fascinating.", "Could you tell me the way to the station, please?")):
        y, r = speak(N, t, voice); put(f"demo{i}", y, r, t, "en", {"female": fe, "child": ch})
    y, r = speak(N, "Listen to me now.", voice, enhance=False); put("n_now_phys", y, r, "Listen to me now.", "en", {"female": fe, "child": ch})
    # the original CHIMERA (Rust engine, rule-based planner): audio and its own realized articulators, every 10 ms
    import subprocess
    from scipy.signal import resample_poly
    from tts_baseline import to_ipa
    ENG = [("eng0", "The physics of the human voice is fascinating.", "en"), ("eng1", "Could you tell me the way to the station, please?", "en"),
           ("eng_fr", "Et je parle aussi français.", "fr")]
    jp, dd = f"{OUT}/engine_jobs.jsonl", f"{OUT}/engine_dump"
    with open(jp, "w") as f:
        for k, t, l in ENG:
            f.write(json.dumps({"name": k, "ipa": to_ipa(t, l), "params": {}}, ensure_ascii=False) + "\n")
    subprocess.run(["./exporter/target/release/dump_speech", jp, dd], check=True)
    cols = json.load(open(f"{dd}/columns.json"))
    for k, t, l in ENG:
        y = resample_poly(np.fromfile(f"{dd}/{k}.f32", dtype="<f4"), 1, 2).astype(np.float32)
        fr = np.fromfile(f"{dd}/{k}.frames", dtype="<f4").reshape(-1, len(cols))
        x = np.stack([fr[:, cols.index(f"x_{n}")] for n in ENGINE_NAMES], 1)
        p = f"{OUT}/{k}.wav"; sf.write(p, norm(y), SR)
        clips[k] = dict(wav=p, text=t, lang=l, seconds=len(y) / SR, words=asr_words(asr, y, t, l), x=np.round(x, 4).tolist(), body={"female": fe, "child": ch})
        print(k, f"{len(y) / SR:.1f}s", flush=True)
    for k, t, l in (("demo_fr", "Et je parle aussi français.", "fr"),):
        y, r = speak(N, t, voice, l); put(k, y, r, t, l, {"female": fe, "child": ch})
    json.dump(dict(names=ENGINE_NAMES, voice=voice, clips=clips), open(f"{OUT}/clips.json", "w"))
    print(f"-> {OUT}/clips.json")


if __name__ == "__main__":
    if sys.argv[1] == "voices":
        voices()
    else:
        build(sys.argv[2] if len(sys.argv) > 2 else "male")
