"""Forced alignment (torchaudio MMS_FA, CTC) of a corpus's transcripts to audio -> word start/end times.

usage: python scripts/align_corpus.py mls_fr|libritts_en|multi [out.json]
multi: the multi-speaker cache (data/s2s/ssl_multi.npz: 24 kHz audio + transcripts); each word keeps its original token.
"""
import glob
import json
import re
import sys
import time
import unicodedata

import soundfile as sf
import torch
import torchaudio
from torchaudio.pipelines import MMS_FA

dev = "cuda" if torch.cuda.is_available() else "cpu"


def romanize(word):
    w = word.lower().replace("œ", "oe").replace("æ", "ae").replace("’", "'")
    w = unicodedata.normalize("NFKD", w)
    w = "".join(c for c in w if not unicodedata.combining(c))
    return re.sub(r"[^a-z']", "", w)


def items(corpus):
    if corpus in ("multi", "more", "lttr"):
        import numpy as np
        z = np.load(f"data/s2s/ssl_{corpus}.npz")
        names, audio, ao, text = z["names"], z["audio"], z["audio_off"], z["text"]
        for k in range(len(names)):
            if str(text[k]).strip():
                yield str(names[k]), (audio[ao[k]:ao[k + 1]].astype(np.float32), 24000), str(text[k])
        return
    if corpus == "mls_fr":
        tr = {}
        for line in open("data/corpora/mls_fr_raw/data/mls_french/dev/transcripts.txt"):
            uid, txt = line.rstrip("\n").split("\t"); tr[uid] = txt
        for f in sorted(glob.glob("data/corpora/mls_french_male/*.flac")):
            uid = f.split("/")[-1][:-5]
            if uid in tr:
                yield uid, f, tr[uid]
    else:
        for f in sorted(glob.glob("data/corpora/libritts_r_male/*/*/*.wav")):
            yield f.split("/")[-1][:-4], f, open(f.replace(".wav", ".normalized.txt")).read().strip()


def main():
    corpus = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else f"data/align_{corpus}.json"
    t0 = time.time()
    model = MMS_FA.get_model(with_star=False).to(dev).eval()
    print(f"model ready ({time.time() - t0:.0f}s) on {dev}", flush=True)
    labels = MMS_FA.get_dict(star=None)
    res, skipped = {}, 0
    for n, (uid, path, text) in enumerate(items(corpus)):
        pairs = [(x, romanize(x)) for x in text.split()]
        pairs = [(x, w) for x, w in pairs if w]
        words = [w for _, w in pairs]
        if not words:
            skipped += 1; continue
        y, sr = path if isinstance(path, tuple) else sf.read(path, dtype="float32")
        if y.ndim > 1: y = y.mean(1)
        wav = torch.from_numpy(y)[None].to(dev)
        if sr != MMS_FA.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, MMS_FA.sample_rate)
        with torch.inference_mode():
            emission, _ = model(wav)
        tokens = [labels[c] for w in words for c in w]
        try:
            ali, scores = torchaudio.functional.forced_align(emission.float(), torch.tensor([tokens], dtype=torch.int32, device=dev), blank=0)
        except Exception as e:
            skipped += 1; print("skip", uid, str(e)[:80]); continue
        spans = torchaudio.functional.merge_tokens(ali[0], scores[0].exp())
        frame = wav.shape[1] / emission.shape[1] / MMS_FA.sample_rate
        out_words, k = [], 0
        for tok, w in pairs:
            sp = spans[k:k + len(w)]; k += len(w)
            out_words.append(dict(word=w, token=tok, start=float(sp[0].start * frame), end=float(sp[-1].end * frame), score=float(sum(s.score for s in sp) / len(sp))))
        res[uid] = dict(words=out_words, text=text, seconds=float(wav.shape[1] / MMS_FA.sample_rate))
        if n % 50 == 0:
            print(f"  {n} utterances ({time.time() - t0:.0f}s)", flush=True)
    json.dump(res, open(out, "w"), ensure_ascii=False)
    sc = [w["score"] for r in res.values() for w in r["words"]]
    print(f"aligned {len(res)} utterances, {len(sc)} words (skipped {skipped}); mean word score {sum(sc) / len(sc):.2f}; {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
