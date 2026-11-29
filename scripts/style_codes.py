"""Voice-style codes of every recording: the VAE voice encoder's posterior (mu, log-variance) per recording.

usage: SET=multi python scripts/style_codes.py [ae] [out]   (default data/voice_ae_real_vae64.pt, data/style_<SET>.npz)
One corpus per process (memory). Each recording's first 10 s, its pYIN pitch statistics on voiced frames, the full band
(no low-pass). Used by train_stageC.py (env STYLE) to condition the planner on another recording of the same speaker.
"""
import os
import sys

import numpy as np
import torch

DEV = "cuda"


def main():
    from diff_chimera.s2s import MelFeatures
    from diff_chimera.voice_ae import load_voice_ae, pitch_stats
    from train_voice_ae_real import _load_set, tensors
    cset = os.environ.get("SET", "multi")
    ae_path = sys.argv[1] if len(sys.argv) > 1 else "data/voice_ae_real_vae64.pt"
    out = sys.argv[2] if len(sys.argv) > 2 else f"data/style_{cset}.npz"
    ae = load_voice_ae(ae_path).eval(); feats = MelFeatures().to(DEV)
    assert ae.vae, "the voice encoder has no VAE head"
    items = _load_set(cset)
    names, spk, split, mus, lvs = [], [], [], [], []
    with torch.no_grad():
        for k, it in enumerate(items):
            n = min(len(it["f0"]), 1000)
            if n < 100:
                continue
            aud, ssl, f0r, vm, mask, N = tensors([(it, 0, n)])
            mu, lv = ae.encode_dist(feats(aud, N), ssl, mask, pitch_stats(f0r, (vm > 0) & mask))
            names.append(it["name"]); spk.append(it["speaker"]); split.append(it["split"])
            mus.append(mu[0].cpu().numpy()); lvs.append(lv[0].cpu().numpy())
            if k % 2000 == 0:
                print(f"  {k}/{len(items)}", flush=True)
    np.savez(out, names=np.array(names), speaker=np.array(spk), split=np.array(split), mu=np.stack(mus), lv=np.stack(lvs))
    s = np.exp(0.5 * np.stack(lvs))
    print(f"{len(names)} recordings, {len(set(spk))} speakers; sigma mean {s.mean():.3f} (min {s.min():.3f}, max {s.max():.3f}) -> {out}")


if __name__ == "__main__":
    main()
