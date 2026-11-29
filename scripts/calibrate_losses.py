"""NOTE: fitting the losses to the mel loss over-widens the formants (B2 407 / B3 437 Hz vs real ~240): the autoencoder's
articulation misplaces formants and blurred peaks lower the L1. data/renderer_losses.pt is instead set from a direct
bandwidth fit (r_sqrt 5.0, r_scale 1, wall 1: B1-B3 172 / 248 / 219 Hz vs real 165 / 225 / 245).

Calibrate the airway's losses on real speech: the physics' formants ring (bandwidths 20-40 % too narrow, diag_metallic.py).

usage: python scripts/calibrate_losses.py [steps] [out]     (default 300, data/renderer_losses.pt)
Only three renderer scalars are trained (Renderer.losses()): a factor on the branch resistances, a resistance growing as
sqrt(f / 1 kHz) (viscous / thermal boundary layers) and a factor on the walls' resistance; everything else (GeomNet, the
breathy source, gains) stays as in data/renderer_breathy.pt. Data: 3 s crops of the multi-speaker training recordings,
resynthesised from their voice-autoencoder states (data/voice_ae_real_z64all.pt, measured pitch on voiced frames), so the
physics output sits on the recording's frames. Loss: RMS-normalised log-mel L1 at two resolutions (80 mels / 1024, and
160 mels / 2048: the finer one sees formant peaks), 50 dB floor. Before / after: formant bandwidths B1-B3 (LPC) and the
held-out mel loss on unseen speakers. Writes all renderer parameters (load_calibration format).
"""
import sys

import numpy as np
import torch
import torchaudio

DEV = "cuda"


def main():
    from diag_metallic import formants, voiced_mask
    from diff_chimera.geomnet import load_geomnet
    from diff_chimera.renderer import Renderer, load_calibration
    from diff_chimera.s2s import MelFeatures, state_to_src
    from diff_chimera.voice_ae import load_voice_ae, pitch_stats
    from train_voice_ae_real import _load_set, tensors
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    out = sys.argv[2] if len(sys.argv) > 2 else "data/renderer_losses.pt"
    r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_breathy.pt").to(DEV)
    for p in r.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        r.log_rsq.fill_(float(np.log(0.3)))         # a plausible start for the sqrt(f) term (its gradient vanishes near 0)
    train = [r.log_rs, r.log_rsq, r.log_wr]
    for p in train:
        p.requires_grad_(True)
    opt = torch.optim.Adam(train, lr=0.03)
    ae = load_voice_ae("data/voice_ae_real_z64all.pt").eval(); feats = MelFeatures().to(DEV)
    items = [it for it in _load_set("multi") if len(it["f0"]) > 320]
    tr = [it for it in items if it["split"] == "train"]; un = [it for it in items if it["split"] == "unseen"][::8][:24]
    print(f"{len(tr)} training recordings, {len(un)} unseen for the check", flush=True)
    mels = [torchaudio.transforms.MelSpectrogram(24000, n_fft=nf, hop_length=240, n_mels=nm, f_min=40, f_max=12000, power=1.0).to(DEV)
            for nf, nm in ((1024, 80), (2048, 160))]
    rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt() + 1e-9

    def mel_loss(y, ref):
        L = 0
        for ms in mels:
            Mg, Mr = ms(y / rms(y)), ms(ref / rms(ref))
            fl = Mr.amax(dim=(1, 2), keepdim=True) * 10 ** (-50 / 20)
            L = L + (torch.log(Mg + fl) - torch.log(Mr + fl)).abs().mean()
        return L / len(mels)

    @torch.no_grad()
    def states(crops):
        aud, ssl, f0r, vm, mask, N = tensors(crops)
        st, z, body = ae(feats(aud, N), ssl, mask, pitch=pitch_stats(f0r, (vm > 0) & mask))
        st = dict(st); st["f0"] = torch.where(vm > 0, f0r, st["f0"])
        return st, body, aud

    def render(st, body, n):
        return r.render(r.geometry(st["x"], body), state_to_src(st))[:, :n]

    def check(tag):
        L, B = [], []
        with torch.no_grad():
            for it in un:
                st, body, aud = states([(it, 0, min(len(it["f0"]), 600))])
                torch.manual_seed(0); y = render(st, body, aud.shape[1])
                L.append(mel_loss(y, aud[:, : y.shape[1]]).item())
                yy = y[0].cpu().numpy(); m, _ = voiced_mask(aud[0].cpu().numpy(), len(yy) // 240)
                B.append(formants(yy / (np.abs(yy).max() + 1e-9) * 0.6, m))
        b = np.nanmedian(np.array(B), 0)
        lo = r.losses()
        print(f"[{tag}] unseen mel loss {np.mean(L):.4f} | bandwidths B1 {b[0]:.0f} B2 {b[1]:.0f} B3 {b[2]:.0f} Hz (real ~131 / 240 / 228) | "
              f"r_scale {lo['r_scale'].item():.2f} r_sqrt {lo['r_sqrt'].item():.2f} wall_scale {lo['wall_scale'].item():.2f}", flush=True)

    with torch.no_grad():
        r.log_rsq.fill_(-9.0)
    check("before (renderer_breathy)")
    with torch.no_grad():
        r.log_rsq.fill_(float(np.log(0.3)))
    rng = np.random.default_rng(0)
    for step in range(steps):
        crops = []
        for _ in range(4):
            it = tr[int(rng.integers(len(tr)))]; r0 = int(rng.integers(0, len(it["f0"]) - 300))
            crops.append((it, r0, 300))
        st, body, aud = states(crops)
        torch.manual_seed(step)
        y = render(st, body, aud.shape[1])
        loss = mel_loss(y, aud[:, : y.shape[1]])
        if not torch.isfinite(loss):
            continue
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            lo = r.losses()
            print(f"  step {step:4d} mel {loss.item():.4f} | r_scale {lo['r_scale'].item():.3f} r_sqrt {lo['r_sqrt'].item():.3f} wall_scale {lo['wall_scale'].item():.3f}", flush=True)
    check("after")
    torch.save({n: p.detach().cpu() for n, p in r.named_parameters() if not n.startswith("geomnet.")}, out)
    print("->", out)


if __name__ == "__main__":
    main()
