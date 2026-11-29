"""Stage C targets from another voice autoencoder, on the same crops (segments, phone timing, edge masks unchanged).

usage: python scripts/retarget_stageC.py <set> [<set> ...]
  data/stageC_z_<set>_phones_m.pt -> data/stageC_<TAG>_<set>_phones_m.pt
Env AE (default data/voice_ae_real_knobs2sing.pt), TAG (default k2s). For every recording the crops come from, the
autoencoder (voice from the recording itself, as prep_stageC.py) gives the realized articulators, abduction, breath
gate and, if it has them, the per-frame voice quality vq, aspiration asp and log lung-pressure factor press; the crop's
target rows are replaced; the speaker's normalised body is re-averaged. Pitch targets (pYIN) are kept.
"""
import os
import sys

import numpy as np
import torch

DEV = "cuda"


def main():
    from diff_chimera.s2s import MelFeatures
    from diff_chimera.voice_ae import load_voice_ae, pitch_stats, voice_norm
    from train_voice_ae_real import _load_set, tensors
    ae = load_voice_ae(os.environ.get("AE", "data/voice_ae_real_knobs2sing.pt")).eval(); feats = MelFeatures().to(DEV)
    tag = os.environ.get("TAG", "k2s")
    for cs in sys.argv[1:]:
        d = torch.load(f"data/stageC_z_{cs}_phones_m.pt", weights_only=False)
        need = {c["utt"] for c in d}
        items = {it["name"]: it for it in _load_set(cs) if it["name"] in need}
        states, bodies = {}, {}
        with torch.no_grad():
            for k, (name, it) in enumerate(items.items()):
                n = min(len(it["f0"]), 1500)
                aud, ssl, f0r, vm, mask, N = tensors([(it, 0, n)])
                st, z, body = ae(feats(aud, N), ssl, mask, pitch=pitch_stats(f0r, (vm > 0) & mask))
                states[name] = {k_: st[k_][0].cpu().numpy() for k_ in ("x", "abduction", "gate", "vq", "asp", "press") if k_ in st}
                bodies.setdefault(it["speaker"], []).append(voice_norm(body)[0].cpu().numpy())
                if k % 2000 == 0:
                    print(f"  {cs} states {k}/{len(items)}", flush=True)
        voice = {s: np.mean(v, 0).astype(np.float32) for s, v in bodies.items()}
        for c in d:
            st = states[c["utt"]]; F = len(c["x"])
            r_ = np.clip(np.round(c["audio_start"] * 100).astype(int) + np.arange(F), 0, len(st["x"]) - 1)
            c["x"] = st["x"][r_].astype(np.float32); c["abd"] = st["abduction"][r_].astype(np.float32); c["gate"] = st["gate"][r_].astype(np.float32)
            for k_ in ("vq", "asp", "press"):
                if k_ in st:
                    c[k_] = st[k_][r_].astype(np.float16)
            c["voice"] = voice[c["speaker"]]
        out = f"data/stageC_{tag}_{cs}_phones_m.pt"
        torch.save(d, out)
        print(f"{cs}: {len(d)} crops from {len(items)} recordings -> {out}", flush=True)
        del d, states


if __name__ == "__main__":
    main()
