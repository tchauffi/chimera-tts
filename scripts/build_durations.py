"""Build the word-duration dataset: engine's natural word durations vs real ones (forced alignment).

usage: python scripts/build_durations.py [align.json] [out.json]
For each aligned MLS utterance: orthographic words -> espeak IPA per word -> the engine's segments and natural
durations (`speak --list-segments`) -> per-word natural duration, to set against the aligned real duration.
Held-out: utterances used by scripts/tts_baseline.py's French test sentences are excluded from `train` and kept as `test`.
"""
import json
import os
import re
import subprocess
import sys
import time

import espeakng_loader

os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = espeakng_loader.get_library_path()
os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
from phonemizer import phonemize  # noqa: E402

from tts_baseline import sentences  # noqa: E402

SPEAK = "./exporter/target/release/speak"
UNSUP = re.compile(r"[-_‿]")


def word_ipa(words):
    """espeak IPA of each word separately (one-to-one with the words)."""
    out = phonemize(words, language="fr-fr", backend="espeak", strip=True, preserve_punctuation=False, with_stress=True)
    return [UNSUP.sub("", w).strip() for w in out]


def main():
    ali_path = sys.argv[1] if len(sys.argv) > 1 else "data/align_mls_fr.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "data/durations_mls_fr.json"
    ali = json.load(open(ali_path))
    test_ids = {os.path.basename(it[1])[:-5] for it in sentences("fr", 40)}
    rows, t0 = [], time.time()
    for n, (uid, u) in enumerate(ali.items()):
        # orthographic words, the same ones the aligner got (those that romanise to something)
        text_words = [w for w in u["text"].split() if re.sub(r"[^a-z']", "", re.sub(r"[^\w']", "", w.lower())) or True]
        if len(text_words) != len(u["words"]):
            continue  # a word romanised to nothing: skip the utterance rather than misalign
        ipas = word_ipa(text_words)
        if any(not w for w in ipas):
            continue
        r = subprocess.run([SPEAK, " ".join(ipas), "/dev/null", "--list-segments"], capture_output=True, text=True)
        try:
            segs = json.loads(r.stdout)
        except json.JSONDecodeError:
            continue
        nat = {}
        for s in segs:
            d = nat.setdefault(s["word"], dict(dur=0.0, n=0, nv=0))
            d["dur"] += s["dur"]; d["n"] += 1; d["nv"] += s["kind"] == "vowel"
        if len(nat) != len(ipas):
            continue
        words = []
        for k, (w, aw) in enumerate(zip(text_words, u["words"])):
            words.append(dict(word=w, ipa=ipas[k], natural=nat[k]["dur"], n_phones=nat[k]["n"], n_vowels=nat[k]["nv"],
                              real=aw["end"] - aw["start"], start=aw["start"], end=aw["end"], score=aw["score"]))
        rows.append(dict(id=uid, test=uid in test_ids, words=words))
        if n % 100 == 0:
            print(f"  {n}/{len(ali)} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(rows, open(out_path, "w"), ensure_ascii=False)
    nw = sum(len(r["words"]) for r in rows)
    print(f"{len(rows)} utterances kept ({sum(r['test'] for r in rows)} held out for testing), {nw} words -> {out_path}")


if __name__ == "__main__":
    main()
