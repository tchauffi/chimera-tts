"""TTS-domain pairs for the enhancer: each real crop's own words spoken by the planner, phone-aligned with the recording.

usage: python scripts/build_tts_pairs.py [planner checkpoint]   (default data/planner_stageC_phones.pt)
For every phone-aligned crop of data/stageC_phones.pt: the planner's tracks with each segment forced to its real duration
(the exact timeline of scripts/align_phones.py), its pitch track scaled to the speaker's median, rendered through the
physics with the speaker's body (the voice autoencoder's, averaged per speaker) -> synthetic audio on the recording's
clock; the target is the real crop. The pairs carry the speaker's voice latent z (data/enh/pairs.npz, averaged per
speaker), the corpus domain and the split. Writes data/enh/tts_pairs.npz (same layout as pairs.npz).
"""
import os
import sys

import numpy as np
import torch

DEV = "cuda"


def main():
    from diff_chimera.geomnet import load_geomnet
    from diff_chimera.planner import load_planner
    from diff_chimera.renderer import Pipeline, Renderer, apply_losses, load_calibration
    from diff_chimera.voice_ae import V_HI, V_LO, VOICE_KEYS
    from train_stageB import frame_times, seg_batch
    path = sys.argv[1] if len(sys.argv) > 1 else "data/planner_stageC_phones.pt"
    data = [d for d in torch.load("data/stageC_phones.pt", weights_only=False) if "durs_ph" in d]
    p = load_planner(path).eval()
    pipe = Pipeline(apply_losses(load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_breathy.pt"), os.environ.get("LOSSES")).to(DEV))
    P = np.load(os.environ.get("PAIRS", "data/enh/pairs.npz"))
    zspk = {}
    for k in range(len(P["speaker"])):
        zspk.setdefault(str(P["speaker"][k]), []).append(P["z"][k])
    zspk = {s: np.mean(v, 0) for s, v in zspk.items()}
    M = np.load("data/s2s/ssl_multi.npz")
    where = {str(n): k for k, n in enumerate(M["names"])}
    audio, ao = M["audio"], M["audio_off"]
    real, synth, zs, dom, split, spk = [], [], [], [], [], []
    with torch.no_grad():
        for i, d in enumerate(data):
            seg, member, pause, real_w, wmask = seg_batch([d], p.vocab)
            if p.n_voice:
                seg["voice"] = torch.tensor(d["voice"], device=DEV)[None]
            h, _ = p.encode(seg)
            durs = torch.zeros(1, seg["tok"].shape[1], device=DEV); durs[0, : len(d["durs_ph"])] = torch.tensor(d["durs_ph"], device=DEV)
            F = int(np.ceil((d["audio_end"] - d["audio_start"]) / 0.01))
            t = frame_times(F)
            v, w = p.decode(h, seg, durs, t[None], t_start=0.11)
            v = v.clone(); v[..., 20] = v[..., 20] * (d["f0_median"] / 110.0)
            vb = {k: V_LO[k] + (V_HI[k] - V_LO[k]) * (float(d["voice"][j]) + 1) / 2 for j, k in enumerate(VOICE_KEYS)}
            body = {k: torch.tensor([x], device=DEV) for k, x in vb.items()}
            torch.manual_seed(i)
            y = pipe(v, w, t, torch.tensor([d["f0_median"]], device=DEV), body)[0][0]
            if not torch.isfinite(y).all():
                continue
            k = where[d["utt"]]; a = audio[ao[k]:ao[k + 1]]
            s0 = int(round(d["audio_start"] * 24000)); n = y.shape[0]
            r = np.zeros(n, np.float32); src = a[max(0, s0): s0 + n].astype(np.float32); r[max(0, -s0): max(0, -s0) + len(src)] = src[: n - max(0, -s0)]
            real.append(r.astype(np.float16)); synth.append(y.cpu().numpy().astype(np.float16))
            zs.append(zspk[d["speaker"]]); dom.append(0 if d["utt"].startswith("mls") else 1); split.append(d["split"]); spk.append(d["speaker"])
            if i % 1000 == 0:
                print(f"  {i}/{len(data)}", flush=True)
    off = np.cumsum([0] + [len(a) for a in real])
    out = os.environ.get("OUT", "data/enh/tts_pairs.npz")
    np.savez(out, real=np.concatenate(real), synth=np.concatenate(synth), off=off, z=np.stack(zs),
             domain=np.array(dom), split=np.array(split), speaker=np.array(spk))
    print(f"{len(real)} TTS-domain pairs, {off[-1] / 24000 / 3600:.2f} h -> {out}")


if __name__ == "__main__":
    main()
