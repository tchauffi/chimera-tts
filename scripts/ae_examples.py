"""Listening examples for voice-autoencoder variants: speech-to-speech of unseen speakers, voice from another recording.

usage: python scripts/ae_examples.py name=ae.pt [name=ae.pt ...]     (writes data/examples/ae_compare/)
Four unseen speakers (two French MLS, two LibriTTS-R; held out of every training), a ~5 s crop of one recording, the
voice (z, body, per-voice source) from a different recording of the same speaker, measured pitch on voiced frames.
Per model: the physics alone (<spk>_<name>_physics.wav) and through the UI enhancer (Env EX_SETS (corpus:speakers, default multi:2,lttr:2; e.g. vocalset:2 for the held-out singers, singing domain),
EX_OUT (output folder); Env ENH, default
data/enhancer_sing.pt; its z from data/voice_ae_real_z64all.pt on the same reference, the space it was trained in).
reel.wav: per speaker, the real crop, then each model's physics, then each model enhanced (beeps: 1 real, then 2.. in
the order given, physics first).
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch

DEV = "cuda"
SR = 24000
OUT = "data/examples/ae_compare"


def main():
    from vocos import Vocos
    from diff_chimera.enhancer import level, load_enhancer
    from diff_chimera.geomnet import load_geomnet
    from diff_chimera.renderer import Renderer, load_calibration
    from diff_chimera.s2s import MelFeatures
    from diff_chimera.voice_ae import load_voice_ae, pitch_stats, resynthesize
    from train_voice_ae_real import _load_set, tensors
    models = [a.split("=", 1) for a in sys.argv[1:]]
    os.makedirs(OUT, exist_ok=True)
    feats = MelFeatures().to(DEV)
    r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_calib_v7.pt").to(DEV)
    G = load_enhancer(os.environ.get("ENH", "data/enhancer_sing.pt"))
    zae = load_voice_ae(os.environ.get("ENH_AE", "data/voice_ae_real_z64all.pt")).eval()   # Env ENH_AE: the AE whose z the enhancer was trained on
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
    norm = lambda y: (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)
    picks = []
    sets = [(x.split(":")[0], int(x.split(":")[1])) for x in os.environ.get("EX_SETS", "multi:2,lttr:2").split(",")]
    out = os.environ.get("EX_OUT", OUT); os.makedirs(out, exist_ok=True)
    for cs, n in sets:
        items = [it for it in _load_set(cs) if it["split"] == "unseen" and len(it["f0"]) >= 500]
        by = {}
        for it in items:
            by.setdefault(it["speaker"], []).append(it)
        for spk in sorted(by)[:: max(1, len(by) // n)][:n]:
            if len(by[spk]) >= 2:
                picks.append((by[spk][0], by[spk][1]))
    aes = [(nm, load_voice_ae(p).eval()) for nm, p in models]
    reel = []

    def beeps(k):
        t = np.arange(int(0.08 * SR)) / SR; b = (0.25 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
        return np.concatenate(sum([[b, np.zeros(int(0.08 * SR), np.float32)] for _ in range(k)], []))
    gap = np.zeros(int(0.4 * SR), np.float32)
    with torch.no_grad():
        for it, ref in picks:
            spk = it["speaker"].replace("/", "_")
            aud, ssl, f0r, vm, mask, N = tensors([(it, 0, 500)])
            raud, rssl, rf0, rvm, rmask, rN = tensors([(ref, 0, min(600, len(ref["f0"])))])
            rmel, mel = feats(raud, rN), feats(aud, N)
            p_ref = pitch_stats(rf0, (rvm > 0) & rmask)
            zz, _ = zae.encode_voice(rmel, rssl, rmask, p_ref)             # the enhancer's voice code (z64all space)
            dom = torch.tensor([2 if it["name"].startswith("vs_") and G.dom.num_embeddings > 2 else 0 if it["name"].startswith("mls") else 1], device=DEV)
            real = norm(aud[0].cpu().numpy()); sf.write(f"{out}/{spk}_real.wav", real, SR)
            phys, enh = [], []
            for nm, ae in aes:
                z, _ = ae.encode_voice(rmel, rssl, rmask, p_ref)
                st, _, body = ae(mel, ssl, mask, z=z)
                st = dict(st); st["f0"] = torch.where(vm > 0, f0r, st["f0"])
                torch.manual_seed(0)
                y = resynthesize(r, st, body)[0, : aud.shape[1]]
                m = voc.feature_extractor(level(y[None]))
                ye = voc.decode(G(m, zz, dom))[0, : y.shape[0]]
                phys.append(norm(y.cpu().numpy())); enh.append(norm(ye.cpu().numpy()))
                sf.write(f"{out}/{spk}_{nm}_physics.wav", phys[-1], SR); sf.write(f"{out}/{spk}_{nm}_enhanced.wav", enh[-1], SR)
            reel += [beeps(1), gap, real, gap]
            for k, y in enumerate(phys + enh):
                reel += [beeps(k + 2), gap, y, gap]
            reel.append(np.zeros(SR, np.float32))
            print(f"{spk} ({it['lang']}, {it['gender']}): {len(aes)} models", flush=True)
    sf.write(f"{out}/reel.wav", np.concatenate(reel), SR)
    print(f"-> {OUT}/reel.wav (per speaker: real, then " + ", ".join(f"{nm} physics" for nm, _ in aes) + ", " + ", ".join(f"{nm} enhanced" for nm, _ in aes) + ")")


if __name__ == "__main__":
    main()
