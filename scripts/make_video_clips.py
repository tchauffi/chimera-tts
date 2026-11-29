"""Audio and articulator tracks for the explainer video (video/render.ts draws it, video/build.py assembles it).

usage: python scripts/make_video_clips.py
Text to speech: the UI's own path (app.neural.Neural.speak: stage C planner -> damped physics -> enhancer 100 %), the
male body, French and English sentences, plus one sentence as physics only. Speech to speech: recordings of speakers
held out of every training (split "unseen"), voice autoencoder -> articulator states and source -> the same physics
(data/renderer_losses.pt) -> enhancer (the recording's own 64-d z) -> Vocos. Writes data/video/clips.json (per clip:
kind, text, words, 100 Hz articulator rows in ENGINE_NAMES order, wav paths) and the wavs (24 kHz).
"""
import base64
import io
import json
import os

import numpy as np
import soundfile as sf
import torch

DEV = "cuda"
OUT = "data/video"
TTS = [("fr", "Bonjour, je suis une voix entièrement simulée par la physique.", True),
       ("fr", "La physique de la voix humaine est fascinante.", True),
       ("en", "Hello, I am a voice made of physics.", True),
       ("en", "Could you tell me the way to the station, please?", True),
       ("fr", "La physique de la voix humaine est fascinante.", False)]


def norm(y):
    return (y / (np.abs(y).max() + 1e-9) * 0.7).astype(np.float32)


def main():
    os.makedirs(OUT, exist_ok=True)
    from diff_chimera.app.neural import Neural
    from diff_chimera.geomnet import ENGINE_NAMES
    clips = []
    N = Neural()
    for i, (lang, text, enh) in enumerate(TTS):
        r = N.speak(dict(text=text, lang=lang, body={"female": 0.0, "child": 0.0}, enhance=enh, strength=1.0))
        y, sr = sf.read(io.BytesIO(base64.b64decode(r["wav"])), dtype="float32")
        p = f"{OUT}/tts{i}.wav"; sf.write(p, norm(y), sr)
        clips.append(dict(kind="tts", lang=lang, text=text, ipa=r["ipa"], enhanced=enh, wav=p, seconds=len(y) / sr,
                          words=r["words"], x=r["frames"]["x"], f0=r["frames"]["f0"]))
        print(f"tts{i} {lang} {'enh' if enh else 'phys'} {len(y) / sr:.1f}s", flush=True)

    # speech to speech
    from vocos import Vocos
    from diff_chimera.enhancer import level
    from diff_chimera.s2s import state_to_src
    from diff_chimera.voice_ae import pitch_stats, resynthesize
    from train_voice_ae_real import _load_set, tensors
    N._load()
    ae, feats, G, voc, pipe = N.ae, N.feats, N.G, N.voc, N.pipe
    r = pipe.renderer if hasattr(pipe, "renderer") else pipe.r
    def crop(it):  # end at the widest pause between 4.5 and 7.5 s (word alignments); the caption is the words before it
        w = it.get("words") or []
        if len(it["f0"]) <= 750:
            return len(it["f0"]), w
        best = None
        for k in range(len(w) - 1):
            gap = w[k + 1][1] - w[k][2]
            if 4.5 <= w[k][2] <= 7.5 and gap >= 0.12 and (best is None or gap > best[0]):
                best = (gap, k)
        if best is None:
            return None
        k = best[1]
        return min(len(it["f0"]), int((w[k][2] + min(0.25, best[0] / 2)) * 100)), w[: k + 1]

    items = []
    for it in _load_set("multi"):
        c = crop(it) if it["split"] == "unseen" and len(it["f0"]) >= 450 else None
        if c:
            it["n"], it["w"] = c; items.append(it)
    pick = []
    for lang in ("fr", "en"):
        for g in ("F", "M"):
            c = [it for it in items if it["lang"] == lang and it["gender"] == g and it["speaker"] not in {p_["speaker"] for p_ in pick}]
            if c:
                pick.append(c[len(c) // 3])
    with torch.no_grad():
        for j, it in enumerate(pick):
            n = it["n"]
            aud, ssl, f0r, vm, mask, Nn = tensors([(it, 0, n)])
            st, z, body = ae(feats(aud, Nn), ssl, mask, pitch=pitch_stats(f0r, (vm > 0) & mask))
            st = dict(st); st["f0"] = torch.where(vm > 0, f0r, st["f0"])
            torch.manual_seed(j)
            y = resynthesize(r, st, body)[0][: aud.shape[1]]   # per-voice source knobs and per-frame pressure if the AE has them
            m = voc.feature_extractor(level(y[None]))
            ye = voc.decode(G(m, z, torch.tensor([1], device=DEV)))[0, : y.shape[0]].cpu().numpy()
            yr = aud[0].cpu().numpy()
            pr, pe = f"{OUT}/s2s{j}_real.wav", f"{OUT}/s2s{j}_resynth.wav"
            sf.write(pr, norm(yr), 24000); sf.write(pe, norm(ye), 24000)
            x = st["x"][0].cpu().numpy()
            assert x.shape[1] == len(ENGINE_NAMES), x.shape
            clips.append(dict(kind="s2s", lang=it["lang"], text=" ".join(a for a, _, _ in it["w"]) if it["w"] else str(it["text"]), gender=it["gender"], speaker=str(it["speaker"]),
                              wav_real=pr, wav=pe, seconds=len(yr) / 24000, x=np.round(x, 4).tolist(), words=[dict(word=a, t0=b, t1=c) for a, b, c in it["w"]],
                              body={k: float(v.reshape(-1)[0]) for k, v in body.items()}))
            print(f"s2s{j} {it['lang']} {it['gender']} {it['speaker']} {len(yr) / 24000:.1f}s: {clips[-1]['text'][:70]}", flush=True)
    json.dump(dict(names=ENGINE_NAMES, clips=clips), open(f"{OUT}/clips.json", "w"))
    print(f"-> {OUT}/clips.json")


if __name__ == "__main__":
    main()
