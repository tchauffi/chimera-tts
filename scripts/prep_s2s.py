"""Cache WavLM features (s2s.SSLFeatures, 50 Hz, fp16) for the speech-to-speech encoder.

usage: python scripts/prep_s2s.py ds            -> data/s2s/ssl_ds.npz   (the paired FDTD dataset, data/ds)
       python scripts/prep_s2s.py ds_bodies     -> data/s2s/ssl_ds_bodies.npz (the varied-body FDTD dataset)
       python scripts/prep_s2s.py real          -> data/s2s/ssl_real.npz (MLS French male + LibriTTS-R male recordings)
       python scripts/prep_s2s.py lttr [min]    -> data/s2s/ssl_lttr.npz (LibriTTS-R train-clean-100, as multi; default 6 min)
       python scripts/prep_s2s.py vocalset      -> data/s2s/ssl_vocalset.npz (VocalSet 1.1, CC BY 4.0, ~/datasets/vocalset:
                                                   20 singers; sung techniques only, cut into <= 10 s pieces, no text)
       python scripts/prep_s2s.py multi [min]   -> data/s2s/ssl_multi.npz (data/corpora/speakers_multi.json: up to [min]
                                                   minutes per speaker, default 6, 2-15 s files; + speaker, lang, gender, text)
Each file holds feats [N, 768] (concatenated), off [n+1], names [n]; real also keeps the 24 kHz audio (float16).
"""
import glob
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from diff_chimera.s2s import SSLFeatures


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "ds"
    os.makedirs("data/s2s", exist_ok=True)
    ssl = SSLFeatures()
    feats, names, audio = [], [], []
    t0 = time.time()
    if which in ("ds", "ds_bodies"):
        for f in sorted(glob.glob(f"data/{which}/shard_*.npz")):
            z = np.load(f)
            au_all, a_off = z["audio"], z["audio_off"]
            for k, name in enumerate(z["names"]):
                y24 = au_all[a_off[k]:a_off[k + 1]].astype(np.float32)
                feats.append(ssl(resample_poly(y24, 2, 3).astype(np.float32))); names.append(str(name))
            print(f"  {f}: {len(names)} utterances ({time.time() - t0:.0f}s)", flush=True)
    elif which == "multi":
        import random
        spk = json.load(open("data/corpora/speakers_multi.json"))
        cap = float(sys.argv[2]) * 60 if len(sys.argv) > 2 else 360.0
        mls_txt = {}
        for part in ("dev", "test"):
            p = f"data/corpora/mls_fr_raw/data/mls_french/{part}/transcripts.txt"
            if os.path.exists(p):
                for line in open(p):
                    u, t = line.rstrip("\n").split("\t"); mls_txt[u] = t
        meta = dict(speaker=[], lang=[], gender=[], text=[])
        rng = random.Random(0)
        for sid, info in sorted(spk.items()):
            files = sorted(glob.glob(f"{info['dir']}/*.flac") + glob.glob(f"{info['dir']}/*.opus") + glob.glob(f"{info['dir']}/*/*.wav"))
            rng.shuffle(files); tot = 0.0
            for f in files:
                if tot >= cap:
                    break
                uid = os.path.splitext(os.path.basename(f))[0]
                if info["corpus"] == "mls_fr":
                    text = mls_txt.get(uid)
                else:
                    tp = f.replace(".wav", ".normalized.txt"); text = open(tp).read().strip() if os.path.exists(tp) else None
                if not text:
                    continue
                y, sr = sf.read(f, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(1)
                d = len(y) / sr
                if not 2.0 <= d <= 15.0:
                    continue
                y24 = resample_poly(y, 3, 2) if sr == 16000 else (y if sr == 24000 else resample_poly(y, 24000, sr))
                y16 = y if sr == 16000 else resample_poly(y24, 2, 3)
                feats.append(ssl(y16.astype(np.float32))); names.append(f"{sid}/{uid}"); audio.append(y24.astype(np.float16))
                for k, v in (("speaker", sid), ("lang", info["lang"]), ("gender", info["gender"]), ("text", text)):
                    meta[k].append(v)
                tot += d
            print(f"  {sid}: {tot / 60:.1f} min ({len(names)} files so far, {time.time() - t0:.0f}s)", flush=True)
    elif which == "more":
        # data/corpora/speakers_more.json: MLS French train (with transcripts) and EARS (long multi-style recordings,
        # cut into 8 s chunks without text: the spontaneous / emotional speech is the point)
        import random
        spk = json.load(open("data/corpora/speakers_more.json"))
        cap = float(sys.argv[2]) * 60 if len(sys.argv) > 2 else 360.0
        mls_txt = {}
        p_ = "data/corpora/mls_fr_raw/data/mls_french/train/transcripts.txt"
        if os.path.exists(p_):
            for line in open(p_):
                u, t = line.rstrip("\n").split("\t"); mls_txt[u] = t
        meta = dict(speaker=[], lang=[], gender=[], text=[])
        rng = random.Random(0)
        for sid, info in sorted(spk.items()):
            if info["corpus"] not in ("mls_fr_train", "ears"):
                continue
            files = sorted(glob.glob(f"{info['dir']}/*.flac") + glob.glob(f"{info['dir']}/*.opus") + glob.glob(f"{info['dir']}/*.wav"))
            rng.shuffle(files); tot = 0.0
            for f in files:
                if tot >= cap:
                    break
                uid = os.path.splitext(os.path.basename(f))[0]
                y, sr = sf.read(f, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(1)
                y24 = resample_poly(y, 3, 2) if sr == 16000 else (y if sr == 24000 else resample_poly(y, 24000, sr))
                if info["corpus"] == "ears":
                    pieces = [(f"{uid}_{k}", y24[k * 8 * 24000:(k + 1) * 8 * 24000], "") for k in range(len(y24) // (8 * 24000))][:3]
                else:
                    text = mls_txt.get(uid)
                    if not text or not 2.0 <= len(y24) / 24000 <= 15.0:
                        continue
                    pieces = [(uid, y24, text)]
                for name, piece, text in pieces:
                    if tot >= cap or np.sqrt((piece ** 2).mean()) < 1e-3:
                        continue
                    piece = piece.astype(np.float32)
                    feats.append(ssl(resample_poly(piece, 2, 3).astype(np.float32))); names.append(f"{sid}/{name}"); audio.append(piece.astype(np.float16))
                    for k_, v_ in (("speaker", sid), ("lang", info["lang"]), ("gender", info["gender"]), ("text", text)):
                        meta[k_].append(v_)
                    tot += len(piece) / 24000
            print(f"  {sid}: {tot / 60:.1f} min ({len(names)} clips so far, {time.time() - t0:.0f}s)", flush=True)
    elif which == "lttr":
        # LibriTTS-R train-clean-100 (speakers_more.json, corpus libritts_r_train): 2-15 s utterances with their
        # normalized transcripts, up to `cap` minutes per speaker
        import random
        spk = json.load(open("data/corpora/speakers_more.json"))
        cap = float(sys.argv[2]) * 60 if len(sys.argv) > 2 else 360.0
        meta = dict(speaker=[], lang=[], gender=[], text=[])
        rng = random.Random(0)
        for sid, info in sorted(spk.items()):
            if info["corpus"] != "libritts_r_train":
                continue
            files = sorted(glob.glob(f"{info['dir']}/*/*.wav")); rng.shuffle(files); tot = 0.0
            for f in files:
                if tot >= cap:
                    break
                tf = f[:-4] + ".normalized.txt"
                if not os.path.exists(tf):
                    continue
                text = open(tf).read().strip()
                y, sr = sf.read(f, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(1)
                y24 = (y if sr == 24000 else resample_poly(y, 24000, sr)).astype(np.float32)
                if not text or not 2.0 <= len(y24) / 24000 <= 15.0 or np.sqrt((y24 ** 2).mean()) < 1e-3:
                    continue
                feats.append(ssl(resample_poly(y24, 2, 3).astype(np.float32))); names.append(f"{sid}/{os.path.basename(f)[:-4]}"); audio.append(y24.astype(np.float16))
                for k_, v_ in (("speaker", sid), ("lang", "en"), ("gender", info["gender"]), ("text", text)):
                    meta[k_].append(v_)
                tot += len(y24) / 24000
            print(f"  {sid}: {tot / 60:.1f} min ({len(names)} clips so far, {time.time() - t0:.0f}s)", flush=True)
    elif which == "vocalset":
        # singing (VocalSet: arpeggios, scales, long tones, song excerpts); techniques that are not sung tone are left out
        skip = ("inhaled", "lip_trill", "trill", "vocal_fry", "fry", "spoken")
        meta = dict(speaker=[], lang=[], gender=[], text=[])
        files = sorted(glob.glob(os.path.expanduser("~/datasets/vocalset/**/*.wav"), recursive=True))
        for i, f in enumerate(files):
            base = os.path.basename(f)[:-4].lower()
            if any(k in f.lower() for k in skip):
                continue
            singer = base.split("_")[0]
            if not singer[:1] in ("m", "f") or not singer[1:].isdigit():
                continue
            y, sr = sf.read(f, dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            y24 = resample_poly(y, 24000, sr).astype(np.float32) if sr != 24000 else y
            for c, a0 in enumerate(range(0, len(y24), 10 * 24000)):
                piece = y24[a0:a0 + 10 * 24000]
                if len(piece) < 2 * 24000 or np.sqrt((piece ** 2).mean()) < 1e-3:
                    continue
                feats.append(ssl(resample_poly(piece, 2, 3).astype(np.float32))); names.append(f"vs_{singer}/{base}_{c}"); audio.append(piece.astype(np.float16))
                for k_, v_ in (("speaker", f"vs_{singer}"), ("lang", "sing"), ("gender", singer[0].upper()), ("text", "")):
                    meta[k_].append(v_)
            if i % 200 == 0:
                print(f"  {i}/{len(files)} files, {len(names)} pieces ({time.time() - t0:.0f}s)", flush=True)
    else:
        files = sorted(glob.glob("data/corpora/mls_french_male/*.flac")) + sorted(glob.glob("data/corpora/libritts_r_male/**/*.wav", recursive=True))
        for i, f in enumerate(files):
            y, sr = sf.read(f, dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            y24 = resample_poly(y, 3, 2) if sr == 16000 else (y if sr == 24000 else resample_poly(y, 24000, sr))
            y16 = y if sr == 16000 else resample_poly(y24, 2, 3)
            feats.append(ssl(y16.astype(np.float32))); names.append(os.path.relpath(f, "data/corpora")); audio.append(y24.astype(np.float16))
            if i % 500 == 0:
                print(f"  {i}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)
    off = np.cumsum([0] + [len(x) for x in feats])
    extra = {k: np.array(v) for k, v in meta.items()} if which in ("multi", "more", "lttr", "vocalset") else {}
    if audio:
        extra.update(audio=np.concatenate(audio), audio_off=np.cumsum([0] + [len(a) for a in audio]))
    np.savez(f"data/s2s/ssl_{which}.npz", feats=np.concatenate(feats), off=off, names=np.array(names), **extra)
    print(f"{len(names)} utterances, {off[-1]} feature frames ({off[-1] / 50 / 3600:.2f} h) -> data/s2s/ssl_{which}.npz ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
