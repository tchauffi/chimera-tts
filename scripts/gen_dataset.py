"""Paired dataset for the differentiable renderer: engine-planned speech rendered by the FDTD voice, with the commanded
control tracks, realized articulators, glottis state and geometry every 10 ms (exporter/src/bin/dump_speech.rs).

usage: python scripts/gen_dataset.py [n_utterances] [out_dir] [bodies]
With "bodies": every utterance gets a random body blend (params "body": {"female": f, "child": c}; 15% the male preset,
else f ~ U(0,1) and, 40% of the time, c ~ U(0,1)), f0 at the blend's default times the random settings' f0 factor.
Texts: French MLS transcripts (6-16 word chunks) and English LibriTTS-R sentences, minus the evaluation sentences.
Settings mix: 15% engine defaults, 45% randomized planner settings (the probe's 26-parameter space), 40% randomized
settings + seeded jitter (segment durations, articulator targets). Splits by text hash: 94/3/3 train/val/test.
Output: <out_dir>/shard_XXXX.npz (audio 24 kHz float16 concatenated, frames float32 concatenated, offsets) and manifest.jsonl.
"""
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import espeakng_loader
import numpy as np
from scipy.signal import resample_poly

os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = espeakng_loader.get_library_path()
os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
from phonemizer import phonemize  # noqa: E402

from tts_baseline import sentences  # noqa: E402
from tts_probe import to_params  # noqa: E402

DUMP = "./exporter/target/release/dump_speech"
LANG = {"fr": "fr-fr", "en": "en-us"}


def ipa_batch(texts, lang):
    out = phonemize(texts, language=LANG[lang], backend="espeak", strip=True, preserve_punctuation=True, with_stress=True, njobs=8)
    res = []
    for ipa in out:
        ipa = re.sub(r"[,;:.!?…]+", " / ", ipa)
        res.append(re.sub(r"[-_‿\"“”«»]", "", ipa).strip(" /"))
    return res


def text_pool(rng):
    excl = {os.path.basename(it[1]).rsplit(".", 1)[0] for it in sentences("fr", 72)}
    fr = []
    for line in open("data/corpora/mls_fr_raw/data/mls_french/dev/transcripts.txt"):
        uid, txt = line.rstrip("\n").split("\t")
        if uid in excl:
            continue
        w = txt.split(); i = 0
        while i < len(w) - 5:
            n = rng.randint(6, 16); fr.append(" ".join(w[i:i + n])); i += n
    excl_en = {it[0] for it in sentences("en", 40)}
    en = []
    for f in glob.glob("data/corpora/libritts_r_partial/LibriTTS_R/dev-clean/*/*/*.normalized.txt"):
        t = open(f).read().strip()
        if t in excl_en or not 4 <= len(t.split()) <= 24:
            continue
        en.append(t)
    return fr, en


TAIL = ["ph_len", "or_len", "velum_port", "teeth_s", "lip_s"]


def run_batch(args):
    bi, jobs, out_dir, reduce = args
    tmp = f"{out_dir}/tmp_{bi}"
    os.makedirs(tmp, exist_ok=True)
    with open(f"{tmp}/jobs.jsonl", "w") as f:
        for j in jobs:
            f.write(json.dumps({"name": j["name"], "ipa": j["ipa"], "params": j["params"]}, ensure_ascii=False) + "\n")
    r = subprocess.run([DUMP, f"{tmp}/jobs.jsonl", tmp], capture_output=True, text=True)
    if r.returncode != 0:
        return bi, 0, r.stderr[-300:]
    cols = json.load(open(f"{tmp}/columns.json"))
    keep = cols.index("ph_area_0")
    audio, frames, a_off, f_off, names = [], [], [0], [0], []
    for j in jobs:
        a = np.fromfile(f"{tmp}/{j['name']}.f32", dtype="<f4")
        cp = f"{tmp}/{j['name']}.columns.json"          # another body: other tract section counts
        cj = json.load(open(cp)) if os.path.exists(cp) else cols
        fr = np.fromfile(f"{tmp}/{j['name']}.frames", dtype="<f4").reshape(-1, len(cj))
        if reduce:  # varied bodies: keep the body-independent columns (controls, articulators, source) + the tail
            fr = np.concatenate([fr[:, :keep], fr[:, [cj.index(c) for c in TAIL]]], 1)
        if not np.isfinite(a).all() or not np.isfinite(fr).all():
            continue
        a24 = resample_poly(a, 1, 2).astype(np.float16)
        audio.append(a24); frames.append(fr); names.append(j["name"])
        a_off.append(a_off[-1] + len(a24)); f_off.append(f_off[-1] + len(fr))
    np.savez(f"{out_dir}/shard_{bi:04d}.npz", audio=np.concatenate(audio), frames=np.concatenate(frames),
             audio_off=np.array(a_off), frame_off=np.array(f_off), names=np.array(names))
    if bi == 0:
        json.dump(cols[:keep] + TAIL if reduce else cols, open(f"{out_dir}/columns.json", "w"))
    for fn in os.listdir(tmp):
        os.remove(f"{tmp}/{fn}")
    os.rmdir(tmp)
    return bi, len(names), ""


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/ds"
    bodies = len(sys.argv) > 3 and sys.argv[3] == "bodies"
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(1 if bodies else 0); nrng = np.random.default_rng(1 if bodies else 0)
    fr, en = text_pool(rng)
    rng.shuffle(fr); rng.shuffle(en)
    n_en = min(int(0.3 * n), len(en)); n_fr = n - n_en
    texts = [("fr", t) for t in fr[:n_fr]] + [("en", t) for t in en[:n_en]]
    print(f"text pool: {len(fr)} French chunks, {len(en)} English sentences; using {n_fr} + {n_en}", flush=True)
    ipas = {}
    for lang in ("fr", "en"):
        tl = [t for l, t in texts if l == lang]
        ipas.update(zip([(lang, t) for t in tl], ipa_batch(tl, lang)))
    jobs = []
    for i, (lang, t) in enumerate(texts):
        u = rng.random()
        if u < 0.15:
            params, kind = {}, "defaults"
        else:
            params = to_params(nrng.normal(0, 0.8, 26)); kind = "random"
            if u >= 0.60:
                params["jitter"] = {"seed": i + 1, "dur_sigma": 0.15, "target_sigma": 0.15}; kind = "random+jitter"
        if bodies:
            fe, ch = (0.0, 0.0) if rng.random() < 0.15 else (rng.random(), rng.random() if rng.random() < 0.4 else 0.0)
            w = {"male": (1 - ch) * (1 - fe), "female": (1 - ch) * fe, "child": ch}
            f0_def = 110.0 * w["male"] + 200.0 * w["female"] + 250.0 * w["child"]
            params["body"] = {"female": round(fe, 4), "child": round(ch, 4)}
            params["f0"] = round(f0_def * params.get("f0", 110.0) / 110.0, 2)
        h = int(hashlib.md5(t.encode()).hexdigest(), 16) % 100
        split = "train" if h < 94 else ("val" if h < 97 else "test")
        jobs.append(dict(name=f"u{i:06d}", lang=lang, text=t, ipa=ipas[(lang, t)], params=params, kind=kind, split=split))
    with open(f"{out_dir}/manifest.jsonl", "w") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    batches = [(bi, jobs[i:i + 40], out_dir, bodies) for bi, i in enumerate(range(0, len(jobs), 40))]
    t0 = time.time(); done = 0
    with ProcessPoolExecutor(14) as ex:
        for bi, k, err in ex.map(run_batch, batches):
            done += k
            if err:
                print(f"batch {bi} failed: {err}", flush=True)
            if bi % 20 == 0:
                print(f"  {done} utterances rendered ({time.time() - t0:.0f}s)", flush=True)
    print(f"done: {done}/{len(jobs)} utterances in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
