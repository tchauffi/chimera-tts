"""Phone-level alignment of the stage C crops: each planner segment's real start and duration in the recording.

usage: python scripts/align_phones.py [in.pt] [out.pt]   (default data/stageC.pt -> data/stageC_phones.pt)
A phoneme CTC recogniser on espeak IPA (facebook/wav2vec2-xlsr-53-espeak-cv-ft, 20 ms frames) gives emissions for the
crop's audio; torchaudio's forced_align places the planner's segment symbols (espeak IPA too; g -> ɡ, dz -> d z,
ɝ -> ɚ, otherwise split into known characters) in it. CTC marks each phone with a short spike, not its boundaries, so:
  word boundaries  from the word alignment (data/align_multi.json); a gap under 60 ms joins the preceding word, a longer
                   one is the crop's pause segment: the timeline is contiguous and matches real time exactly
  within a word    phone boundaries midway between consecutive phones' spikes, the first at the word's start, the last at
                   its end; every phone at least 15 ms (the word's duration is kept)
Crops with a mean token probability below 0.2, or whose words cannot be found, keep only word-level timing.
"""
import json
import sys

import numpy as np
import torch
import torchaudio
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from transformers import Wav2Vec2ForCTC

DEV = "cuda"
NAME = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
SUBST = {"g": ["ɡ"], "dz": ["d", "z"], "ɝ": ["ɚ"]}


def tokens_of(sym, vocab):
    if sym in vocab:
        return [vocab[sym]]
    if sym in SUBST and all(s in vocab for s in SUBST[sym]):
        return [vocab[s] for s in SUBST[sym]]
    parts = [c for c in sym if c in vocab]
    return [vocab[c] for c in parts] or None


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/stageC.pt"
    out = sys.argv[2] if len(sys.argv) > 2 else "data/stageC_phones.pt"
    data = torch.load(src, weights_only=False)
    vocab = json.load(open(hf_hub_download(NAME, "vocab.json")))
    model = Wav2Vec2ForCTC.from_pretrained(NAME).to(DEV).eval().half()
    import os
    cset = os.environ.get("SET", "multi")   # the corpus the crops come from (data/s2s/ssl_<SET>.npz, data/align_<SET>.json)
    z = np.load(f"data/s2s/ssl_{cset}.npz")
    names, audio, ao = z["names"], z["audio"], z["audio_off"]
    where = {str(n): k for k, n in enumerate(names)}
    walign = json.load(open(f"data/align_{cset}.json"))
    ok = bad = 0
    for i, d in enumerate(data):
        k = where[d["utt"]]
        y24 = audio[ao[k]:ao[k + 1]].astype(np.float32)
        w0, w1 = d["audio_start"] + d["t_start"], d["audio_end"] - 0.2         # first word start, last word end (s)
        a0, a1 = max(0.0, w0 - 0.05), w1 + 0.05
        y16 = resample_poly(y24[int(a0 * 24000):int(a1 * 24000)], 2, 3).astype(np.float32)
        segs = [j for j, t in enumerate(d["tok"]) if t != "‖"]
        toks, owner = [], []
        for j in segs:
            tt = tokens_of(d["tok"][j], vocab)
            if tt is None:
                toks = None; break
            toks += tt; owner += [j] * len(tt)
        if toks is None or len(y16) < 1600:
            bad += 1; continue
        with torch.inference_mode():
            x = torch.tensor((y16 - y16.mean()) / (y16.std() + 1e-7), device=DEV, dtype=torch.float16)[None]
            em = torch.log_softmax(model(x).logits.float(), -1)
        if em.shape[1] < len(toks) + 2:
            bad += 1; continue
        try:
            ali, sc = torchaudio.functional.forced_align(em, torch.tensor([toks], dtype=torch.int32, device=DEV), blank=vocab["<pad>"])
        except RuntimeError:
            bad += 1; continue
        spans = torchaudio.functional.merge_tokens(ali[0], sc[0].exp())
        fr = (a1 - a0) / em.shape[1]
        if len(spans) != len(toks):
            bad += 1; continue
        spike = {}
        for sp, j in zip(spans, owner):
            spike.setdefault(j, a0 + (sp.start + 0.5) * fr)
        score = float(np.mean([s_.score for s_ in spans]))
        # the crop's words in the word alignment (by the first word's start)
        aw = walign.get(d["utt"], {}).get("words", [])
        k0 = next((q for q, w in enumerate(aw) if abs(w["start"] - w0) < 1e-4), None)
        nw = len(d["word_real"])
        if k0 is None or k0 + nw > len(aw) or score < 0.2:
            bad += 1; continue
        ws = [aw[k0 + q]["start"] for q in range(nw)]; we = [aw[k0 + q]["end"] for q in range(nw)]
        for q in range(nw - 1):  # a gap under 60 ms belongs to the preceding word
            if ws[q + 1] - we[q] <= 0.06:
                we[q] = ws[q + 1]
        durs = [0.0] * len(d["tok"])
        for q in range(nw):
            mine = [j for j in segs if d["word_of"][j] == q]
            c = [spike[j] for j in mine]
            b = [ws[q]] + [(c[i - 1] + c[i]) / 2 for i in range(1, len(c))] + [we[q]]
            dd = np.maximum(np.diff(b), 0.015)
            dd = dd * (we[q] - ws[q]) / dd.sum()
            for j, x in zip(mine, dd):
                durs[j] = float(x)
        for j, t in enumerate(d["tok"]):
            if t == "‖":
                q = d["word_of"][j + 1]
                durs[j] = ws[q] - we[q - 1]
        if min(durs) <= 0:
            bad += 1; continue
        d["durs_ph"], d["ph_score"] = [float(x) for x in durs], score
        ok += 1
        if i % 1000 == 0:
            print(f"  {i}/{len(data)}: {ok} aligned, {bad} kept word-level", flush=True)
    torch.save(data, out)
    sc = [d["ph_score"] for d in data if "ph_score" in d]
    print(f"{ok} crops phone-aligned (mean token probability {np.mean(sc):.2f}), {bad} kept word-level -> {out}")


if __name__ == "__main__":
    main()
