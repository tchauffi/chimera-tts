"""Vowel tokens from aligned French speech: one 80 ms analysis window per vowel, at its nucleus.

usage: python scripts/extract_vowel_tokens.py [durations.json] [out.json]
Each word's real span (forced alignment) is split between its segments in proportion to the engine's natural
durations; a vowel's window is then snapped (+-40 ms) to the most periodic nearby frame. Held-out test utterances
(flag `test` in durations.json) are left out. Tokens: vowel (and nasalisation), speaker, f0, harmonic levels < 3.5 kHz.
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from diff_chimera.fitting import SR, WIN, harmonic_levels, refine_f0

SPEAK = "./exporter/target/release/speak"
VOWELS = set("i e ɛ a ɑ ɔ o u y ø œ ə".split())


def periodicity(x):
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    lo, hi = int(SR / 300), int(SR / 70)
    k = lo + int(np.argmax(ac[lo:hi]))
    return SR / k, float(ac[k] / (ac[0] + 1e-12))


def one(row):
    uid = row["id"]
    y, sr = sf.read(f"data/corpora/mls_french_male/{uid}.flac", dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    assert sr == SR
    words = row["words"]
    ipa = " ".join(w["ipa"] for w in words)
    segs = json.loads(subprocess.run([SPEAK, ipa, "/dev/null", "--list-segments"], capture_output=True, text=True).stdout)
    by_word = {}
    for i, s in enumerate(segs):
        by_word.setdefault(s["word"], []).append(i)
    floor = np.percentile(np.abs(y), 30) + 1e-4
    out = []
    for k, w in enumerate(words):
        idx = by_word.get(k, [])
        if not idx: continue
        nat = np.array([segs[i]["dur"] for i in idx]); r = (w["end"] - w["start"]) / nat.sum()
        edges = w["start"] + np.concatenate([[0.0], np.cumsum(nat * r)])
        vow_idx = [j for j, i in enumerate(idx) if segs[i]["kind"] == "vowel"]
        for j, i in enumerate(idx):
            s = segs[i]
            if s["kind"] != "vowel" or s["ipa"] not in VOWELS: continue
            if edges[j + 1] - edges[j] < 0.06: continue
            c0 = 0.5 * (edges[j] + edges[j + 1])
            best = None
            for d in np.arange(-0.04, 0.0401, 0.01):
                c = c0 + d
                if not (w["start"] + 0.04 <= c <= w["end"] - 0.04): continue
                n = int(c * SR)
                if n - WIN // 2 < 0 or n + WIN // 2 > len(y): continue
                f0e, per = periodicity(y[n - 512: n + 512])
                rms = float(np.sqrt(np.mean(y[n - 400: n + 400] ** 2)))
                if per > 0.55 and rms > 2 * floor and (best is None or per > best[0]):
                    best = (per, n, f0e)
            if best is None: continue
            per, n, f0e = best
            seg = y[n - WIN // 2: n + WIN // 2].astype(np.float64)
            f0 = float(refine_f0(seg, f0e))
            if not 70 <= f0 <= 300: continue
            fq, db = harmonic_levels(seg, f0)
            if len(fq) < 8: continue
            out.append(dict(utt=uid, spk=uid.split("_")[0], word=w["word"], vowel=s["ipa"], nasal=bool(s["nasal"]), stress=s["stress"],
                            word_final=bool(j == vow_idx[-1]), t=n / SR, f0=f0, per=per, fq=fq.tolist(), db=db.tolist()))
    return out


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/durations_mls_fr.json"
    dst = sys.argv[2] if len(sys.argv) > 2 else "data/vowel_tokens_fr.json"
    rows = [r for r in json.load(open(src)) if not r["test"]]
    t0 = time.time()
    with ProcessPoolExecutor(14) as ex:
        toks = [t for part in ex.map(one, rows, chunksize=8) for t in part]
    json.dump(toks, open(dst, "w"))
    from collections import Counter
    c = Counter((t["vowel"] + ("̃" if t["nasal"] else "")) for t in toks)
    print(f"{len(toks)} vowel tokens from {len(rows)} utterances in {time.time() - t0:.0f}s -> {dst}")
    print("by vowel:", dict(sorted(c.items(), key=lambda kv: -kv[1])))
    print("speakers:", dict(Counter(t["spk"] for t in toks)))


if __name__ == "__main__":
    main()
