"""Stage C data: real speech's trajectories (from the voice autoencoder) as targets for the TTS planner.

usage: python scripts/prep_stageC.py [out.pt]
Env UNSEEN=1: the unseen speakers only instead (for speaker-adaptation tests, e.g. data/stageC_unseen.pt).
Env SET (one corpus of train_voice_ae_real._load_set: multi, more, lttr; default: load_multi()), AE (voice autoencoder,
default data/voice_ae_real_v4.pt; e.g. data/voice_ae_real_z64all.pt). Run one corpus per process (memory), then
align_phones.py with the same SET, then merge the files (train_stageC.py takes a comma-separated list in DATA).
For every recording of the multi-speaker set except the unseen speakers (data/s2s/ssl_multi.npz, word alignment
data/align_multi.json): the voice autoencoder v4 gives the realized articulators, abduction and breath gate at 100 Hz;
the pitch target is pYIN on voiced frames, divided by the speaker's median pitch and multiplied by 110 Hz (the planner
speaks around 110 Hz; any voice's pitch is a scale away). The speaker's body is the average over its recordings.
Crops of 8 words (step 6) get the planner's segments (exporter plan_segments, espeak IPA), pause segments where the speaker
paused > 60 ms, the real word durations, and the target frames on the planner's clock (speech starts at 0.11 s).
Crops whose planned words do not map one to one onto the aligned words are skipped.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

import espeakng_loader
import numpy as np
import torch

os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = espeakng_loader.get_library_path()
os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
from phonemizer import phonemize  # noqa: E402

from diff_chimera.planner import KINDS  # noqa: E402
from diff_chimera.s2s import MelFeatures  # noqa: E402
from diff_chimera.voice_ae import VOICE_KEYS, load_voice_ae, pitch_stats, voice_norm  # noqa: E402

DEV = "cuda"
PLAN = "./exporter/target/release/plan_segments"
PAUSE = "‖"
T_START = 0.11
LANG = {"fr": "fr-fr", "en": "en-us"}


def ipa_batch(texts, lang):
    out = phonemize(texts, language=LANG[lang], backend="espeak", strip=True, preserve_punctuation=True, with_stress=True, njobs=8)
    return [re.sub(r"[-_‿\"“”«»]", "", re.sub(r"[,;:.!?…]+", " / ", x)).strip(" /") for x in out]


def main():
    from train_voice_ae_real import _load_set, load_multi, tensors
    out = sys.argv[1] if len(sys.argv) > 1 else "data/stageC.pt"
    items = _load_set(os.environ["SET"]) if os.environ.get("SET") else load_multi()[0]
    keep_unseen = os.environ.get("UNSEEN") == "1"
    items = [it for it in items if (it["split"] == "unseen") == keep_unseen and it["words"]]
    ae = load_voice_ae(os.environ.get("AE", "data/voice_ae_real_v4.pt")); feats = MelFeatures().to(DEV)
    # speaker pitch medians (pYIN, voiced frames)
    med = {}
    for it in items:
        f = it["f0"][(~np.isnan(it["f0"])) & (it["vprob"] > 0.5)]
        med.setdefault(it["speaker"], []).append(f)
    med = {s: float(np.median(np.concatenate(v))) if sum(len(x) for x in v) else 110.0 for s, v in med.items()}
    # the voice autoencoder's states per recording
    states, bodies = {}, {}
    with torch.no_grad():
        for k, it in enumerate(items):
            n = min(len(it["f0"]), 1500)
            aud, ssl, f0r, vm, mask, N = tensors([(it, 0, n)])
            st, z, body = ae(feats(aud, N), ssl, mask, pitch=pitch_stats(f0r, (vm > 0) & mask))
            states[it["name"]] = dict(x=st["x"][0].cpu().numpy(), abd=st["abduction"][0].cpu().numpy(), gate=st["gate"][0].cpu().numpy())
            bodies.setdefault(it["speaker"], []).append(voice_norm(body)[0].cpu().numpy())
            if k % 1000 == 0:
                print(f"  states {k}/{len(items)}", flush=True)
    voice = {s: np.mean(v, 0).astype(np.float32) for s, v in bodies.items()}
    # crops
    crops = []
    for it in items:
        W = it["words"]
        for s0 in range(0, max(1, len(W) - 7), 6):
            ws = W[s0:s0 + 8]
            if len(ws) >= 5:
                crops.append((it, ws))
    plans = {}
    for lang in ("fr", "en"):
        sel = [i for i, (it, _) in enumerate(crops) if it["lang"] == lang]
        ipas = ipa_batch([" ".join(w[0] for w in crops[i][1]) for i in sel], lang)
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for i, ipa in zip(sel, ipas):
                f.write(json.dumps({"name": f"c{i}", "ipa": ipa, "params": {}}, ensure_ascii=False) + "\n")
            path = f.name
        for line in subprocess.run([PLAN, path], capture_output=True, text=True, check=True).stdout.splitlines():
            j = json.loads(line); plans[j["name"]] = j["segments"]
    bad_map = lambda segs, ws: not segs or any(s.get("word") is None for s in segs) or max(s["word"] for s in segs) != len(ws) - 1
    # fallback when espeak merged words ("I am" -> one word): phonemize each word on its own, joined by spaces
    fails = [i for i, (it, ws) in enumerate(crops) if bad_map(plans.get(f"c{i}"), ws)]
    rescued = 0
    for lang in ("fr", "en"):
        sel = [i for i in fails if crops[i][0]["lang"] == lang]
        if not sel:
            continue
        words = [w[0] for i in sel for w in crops[i][1]]
        wipa = ipa_batch(words, lang)
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            k = 0
            for i in sel:
                n = len(crops[i][1]); parts = [x.replace(" ", "").replace("/", "") for x in wipa[k:k + n]]; k += n
                if all(parts):
                    f.write(json.dumps({"name": f"c{i}", "ipa": " ".join(parts), "params": {}}, ensure_ascii=False) + "\n")
            path = f.name
        for line in subprocess.run([PLAN, path], capture_output=True, text=True, check=True).stdout.splitlines():
            j = json.loads(line)
            if not bad_map(j["segments"], crops[int(j["name"][1:])][1]):
                plans[j["name"]] = j["segments"]; rescued += 1
    print(f"  word mapping: {len(fails)} crops failed with whole-crop IPA, {rescued} rescued by per-word IPA", flush=True)
    data, skipped = [], 0
    for i, (it, ws) in enumerate(crops):
        segs = plans.get(f"c{i}")
        if bad_map(segs, ws):
            skipped += 1; continue
        en = float(it["lang"] == "en")
        tok, kinds, stress, flags, durs, word_of = [], [], [], [], [], []
        for k, wd in enumerate(ws):
            if k > 0 and wd[1] - ws[k - 1][2] > 0.06:
                tok.append(PAUSE); kinds.append(KINDS.index("pause")); stress.append(0); flags.append([0.0, 1.0, en])
                durs.append(wd[1] - ws[k - 1][2]); word_of.append(-1)
            mine = [s for s in segs if s["word"] == k]
            for j, s in enumerate(mine):
                tok.append(s["ipa"]); kinds.append(KINDS.index(s["kind"]) if s["kind"] in KINDS else KINDS.index("?"))
                stress.append(0 if s["stress"] is None else int(s["stress"]) + 1)
                flags.append([float(s.get("nasal", False)), float(j == len(mine) - 1), en])
                durs.append(s["t1"] - s["t0"]); word_of.append(k)
        a_start, a_end = ws[0][1] - T_START, ws[-1][2] + 0.2
        F = int(np.ceil((a_end - a_start) / 0.01))
        st = states[it["name"]]
        rows = np.round(a_start * 100).astype(int) + np.arange(F)
        ok = (rows >= 0) & (rows < len(st["x"]))
        r_ = np.clip(rows, 0, len(st["x"]) - 1)
        f0 = it["f0"][np.clip(rows, 0, len(it["f0"]) - 1)].copy()
        voiced = (~np.isnan(f0)) & (it["vprob"][np.clip(rows, 0, len(it["vprob"]) - 1)] > 0.5) & ok
        f0n = np.where(voiced, f0 * 110.0 / med[it["speaker"]], np.nan).astype(np.float32)
        data.append(dict(utt=it["name"], speaker=it["speaker"], lang=it["lang"], split=it["split"], text=" ".join(w[0] for w in ws),
                         tok=tok, kinds=kinds, stress=stress, flags=flags, durs=durs, word_of=word_of,
                         word_real=[w[2] - w[1] for w in ws], audio_start=a_start, audio_end=a_end, t_start=T_START, params=[0.0] * 26,
                         voice=voice[it["speaker"]], f0_median=med[it["speaker"]],
                         x=st["x"][r_].astype(np.float32), abd=st["abd"][r_].astype(np.float32), gate=st["gate"][r_].astype(np.float32),
                         f0n=f0n, valid=ok))
    torch.save(data, out)
    from collections import Counter
    print(f"{len(data)} crops ({skipped} skipped: word mapping) from {len(items)} recordings, {len(voice)} speakers; "
          f"{dict(Counter((d['lang'], d['split']) for d in data))} -> {out}")


if __name__ == "__main__":
    main()
