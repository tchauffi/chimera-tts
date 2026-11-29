"""Paired data for the enhancer: every real multi-speaker recording and its resynthesis through the physics.

usage: python scripts/build_enhancer_data.py [max_seconds]   (default 10: the first 10 s of each recording)
Env LOSSES (airway-loss calibration applied to both renderers, e.g. data/renderer_losses.pt), AE (voice autoencoder, default data/voice_ae_real_v4.pt), SETS (default multi; e.g. multi,more), OUT (default data/enh/pairs.npz).
For each recording of data/s2s/ssl_multi.npz: voice autoencoder v4 (voice from the recording itself) -> state, measured
pitch on voiced frames -> renderer (70% the breathy pulse, data/renderer_breathy.pt; 30% the engine pulse, v7) ->
synthetic audio aligned with the real recording (same frames). Keeps z (the 16-d voice latent), the corpus (MLS: 16 kHz
audio with room noise; LibriTTS-R: restored, clean), the split of train_voice_ae_real.py (unseen speakers held out).
Writes data/enh/pairs.npz: real and synth audio (24 kHz float16, concatenated), offsets, z, domain, split, speaker.
"""
import os
import sys
import time

import numpy as np
import torch

from diff_chimera.geomnet import load_geomnet
from diff_chimera.renderer import Renderer, apply_losses, load_calibration
from diff_chimera.s2s import MelFeatures, state_to_src
from diff_chimera.voice_ae import load_voice_ae, pitch_stats, resynthesize

DEV = "cuda"


def main():
    from train_voice_ae_real import load_multi, tensors
    max_s = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    os.makedirs("data/enh", exist_ok=True)
    items, _ = load_multi(os.environ.get("SETS", "multi").split(","))
    out = os.environ.get("OUT", "data/enh/pairs.npz")
    ae = load_voice_ae(os.environ.get("AE", "data/voice_ae_real_v4.pt")); feats = MelFeatures().to(DEV)
    rs = [apply_losses(load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), c), os.environ.get("LOSSES")).to(DEV)
          for c in ("data/renderer_breathy.pt", "data/renderer_calib_v7.pt")]
    rng = np.random.default_rng(0)
    real, synth, zs, dom, split, spk, names = [], [], [], [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for k, it in enumerate(items):
            n = min(len(it["f0"]), int(max_s * 100))
            aud, ssl, f0r, vm, mask, N = tensors([(it, 0, n)])
            st, z, body = ae(feats(aud, N), ssl, mask, pitch=pitch_stats(f0r, (vm > 0) & mask))
            st = dict(st); st["f0"] = torch.where(vm > 0, f0r, st["f0"])
            r = rs[0] if rng.random() < 0.7 else rs[1]
            torch.manual_seed(k)
            y = resynthesize(r, st, body)[0][: aud.shape[1]]   # per-frame vq / asp / press and per-voice source knobs, if the AE has them
            if not torch.isfinite(y).all():
                continue
            real.append(aud[0].cpu().numpy().astype(np.float16)); synth.append(y.cpu().numpy().astype(np.float16))
            zs.append(z[0].cpu().numpy()); dom.append(2 if it["name"].startswith("vs_") else 0 if it["name"].startswith("mls") else 1)   # 2: singing (VocalSet)
            split.append(it["split"]); spk.append(it["speaker"]); names.append(it["name"])
            if k % 500 == 0:
                print(f"  {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    off = np.cumsum([0] + [len(a) for a in real])
    np.savez(out, real=np.concatenate(real), synth=np.concatenate(synth), off=off, z=np.stack(zs),
             domain=np.array(dom), split=np.array(split), speaker=np.array(spk), names=np.array(names))
    print(f"{len(real)} pairs, {off[-1] / 24000 / 3600:.2f} h -> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
