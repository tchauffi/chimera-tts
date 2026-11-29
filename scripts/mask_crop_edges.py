"""Mask the target frames of stage C crops that belong to the neighbouring words.

usage: python scripts/mask_crop_edges.py <set> [<set> ...]   (data/stageC_z_<set>_phones.pt -> data/stageC_z_<set>_phones_m.pt)
A crop is 8 words cut out of a longer recording, with targets from 0.11 s before its first word to 0.2 s after its last.
In about 80 % of crops the next word starts within 0.2 s (median 0.06 s): those tail frames show the speaker starting
another word, so the planner learned to articulate a phantom word after the last one (an artefact at sentence ends).
Frames after the last word's end + 30 ms are marked invalid when the next word starts less than 0.25 s later, and frames
before the first word's start - 30 ms when the previous word ended less than 0.11 s earlier. Sentence-final crops keep
their tail (they teach the real ending).
"""
import sys

import numpy as np
import torch


def main():
    from train_voice_ae_real import _load_set
    for cs in sys.argv[1:]:
        d = torch.load(f"data/stageC_z_{cs}_phones.pt", weights_only=False)
        words = {it["name"]: it["words"] for it in _load_set(cs)}
        n_tail = n_head = 0
        for c in d:
            ws = words[c["utt"]]
            first, last = c["audio_start"] + c["t_start"], c["audio_end"] - 0.2
            nxt = [w[1] for w in ws if w[1] > last + 1e-3]
            prv = [w[2] for w in ws if w[2] < first - 1e-3]
            v = np.asarray(c["valid"]).copy(); F = len(v)
            t = c["audio_start"] + 0.01 * np.arange(F)                 # recording time of each target frame
            if nxt and nxt[0] - last < 0.25:
                v[t > last + 0.03] = False; n_tail += 1
            if prv and first - prv[-1] < 0.11:
                v[t < first - 0.03] = False; n_head += 1
            c["valid"] = v
        torch.save(d, f"data/stageC_z_{cs}_phones_m.pt")
        print(f"{cs}: {len(d)} crops, tail masked in {n_tail}, head masked in {n_head} -> data/stageC_z_{cs}_phones_m.pt", flush=True)


if __name__ == "__main__":
    main()
