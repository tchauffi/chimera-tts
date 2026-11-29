"""Where does the metallic timbre come from? Acoustic measures of each stage against the real voice, on time-aligned pairs.

usage: python scripts/diag_metallic.py [pairs.npz] [enhancer]   (default data/enh/pairs_z64all_multi.npz, data/enhancer_z64all.pt)
Unseen-speaker pairs (physics resynthesis, real recording; same frames). Versions: real, real through Vocos only, physics,
physics through Vocos, physics + enhancer + Vocos. Measures on the real recording's voiced frames (pYIN):
  B1 B2 B3   formant bandwidths (Hz; LPC order 12 at 10 kHz, the three lowest resonances 200-4000 Hz): too narrow = ringing
  CPP        cepstral peak prominence (dB): periodicity of the whole spectrum (too high = buzzy, too clean)
  harm 2-6k  harmonic-to-interharmonic energy ratio in 2-6 kHz (dB): high-frequency harmonicity, the classic metallic cue
  HF         energy 4-8 kHz relative to 0-4 kHz (dB): breathiness / brightness
  LTAS       long-term spectrum in 1/3-octave bands, as the difference to the real one (dB)
Writes data/examples/metallic/*.wav (first 4 pairs, every version).
"""
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

DEV = "cuda"
SR = 24000


def voiced_mask(y, n):
    f0, vf, _ = librosa.pyin(resample_poly(y, 2, 3).astype(np.float64), fmin=60, fmax=450, sr=16000, frame_length=1024, hop_length=160)
    m = np.zeros(n, bool); f = np.full(n, np.nan); k = min(n, len(vf))
    m[:k] = vf[:k]; f[:k] = f0[:k]
    return m, f


def formants(y, mask):
    x = resample_poly(y, 5, 12)          # 24 -> 10 kHz
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])
    fl, hop = 250, 100; bws = []
    for i in np.flatnonzero(mask):
        seg = x[i * hop: i * hop + fl]
        if len(seg) < fl or np.abs(seg).max() < 1e-4:
            continue
        a = librosa.lpc((seg * np.hamming(fl)).astype(np.float64), order=12)
        r = np.roots(a); r = r[np.imag(r) > 0]
        fr = np.angle(r) * 10000 / (2 * np.pi); bw = -10000 / np.pi * np.log(np.abs(r))
        k = (fr > 200) & (fr < 4000) & (bw < 1500)
        fr, bw = fr[k], bw[k]
        if len(fr) >= 3:
            o = np.argsort(fr)[:3]; bws.append(bw[o])
    return np.median(np.array(bws), 0) if bws else np.full(3, np.nan)


def spectral(y, mask, f0):
    n_fft, hop = 2048, 240
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, center=False)) + 1e-9
    n = min(S.shape[1], len(mask)); S = S[:, :n]; m = mask[:n]; f = f0[:n]
    fr = np.fft.rfftfreq(n_fft, 1 / SR)
    P = S ** 2
    hf = 10 * np.log10(P[(fr >= 4000) & (fr < 8000)][:, m].sum() / P[(fr < 4000)][:, m].sum())
    # cepstral peak prominence (60-400 Hz quefrency range)
    L = np.log(S[:, m]); C = np.abs(np.fft.irfft(L, axis=0))
    q = np.arange(C.shape[0]) / SR; k = (q > 1 / 400) & (q < 1 / 60)
    Cd = 20 * np.log10(C[k] + 1e-9); qq = q[k]
    cpp = []
    for j in range(Cd.shape[1]):
        p = np.polyfit(qq, Cd[:, j], 1); cpp.append((Cd[:, j] - np.polyval(p, qq)).max())
    # harmonicity 2-6 kHz: energy at harmonics of f0 vs half-way between
    hr = []
    for j in np.flatnonzero(m):
        if not np.isfinite(f[j]):
            continue
        h = np.arange(np.ceil(2000 / f[j]), np.floor(6000 / f[j]))
        if len(h) < 3:
            continue
        on = np.interp(h * f[j], fr, P[:, j]).sum(); off = np.interp((h + 0.5) * f[j], fr, P[:, j]).sum()
        hr.append(10 * np.log10(on / off))
    # 1/3-octave LTAS
    edges = 100 * 2 ** (np.arange(0, 22) / 3); edges = edges[edges < 11000]
    lt = np.array([10 * np.log10(P[(fr >= a) & (fr < b)][:, m].mean() + 1e-12) for a, b in zip(edges[:-1], edges[1:])])
    return hf, float(np.median(cpp)), float(np.median(hr)) if hr else np.nan, lt, edges


def main():
    from vocos import Vocos
    from diff_chimera.enhancer import level, load_enhancer
    path = sys.argv[1] if len(sys.argv) > 1 else "data/enh/pairs_z64all_multi.npz"
    G = load_enhancer(sys.argv[2] if len(sys.argv) > 2 else "data/enhancer_z64all.pt")
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
    P = np.load(path); split = P["split"]; off = P["off"]
    keys = [k for k in range(len(split)) if split[k] == "unseen" and off[k + 1] - off[k] > 4 * SR][::6][:30]
    real_all, syn_all = P["real"], P["synth"]
    out = "data/examples/metallic"; os.makedirs(out, exist_ok=True)

    @torch.no_grad()
    def vocode(y, z=None):
        m = voc.feature_extractor(level(torch.tensor(y, device=DEV)[None]))
        if z is not None:
            m = G(m, torch.tensor(z, device=DEV)[None].float(), torch.tensor([1], device=DEV))
        return voc.decode(m)[0, : len(y)].cpu().numpy()

    names = ["real", "real>vocos", "physics", "physics>vocos", "physics>enh>vocos"]
    R = {k: [] for k in names}
    for i, k in enumerate(keys):
        yr = real_all[off[k]:off[k + 1]].astype(np.float32)[: 6 * SR]; ys = syn_all[off[k]:off[k + 1]].astype(np.float32)[: 6 * SR]
        V = dict(zip(names, (yr, vocode(yr), ys, vocode(ys), vocode(ys, P["z"][k]))))
        n = len(yr) // 240
        mask, f0 = voiced_mask(yr, n)
        for nm, y in V.items():
            y = y / (np.abs(y).max() + 1e-9) * 0.6
            R[nm].append((formants(y, mask), *spectral(y, mask, f0)))
            if i < 4:
                sf.write(f"{out}/{i}_{nm.replace('>', '_')}.wav", y.astype(np.float32), SR)
    print(f"{len(keys)} unseen pairs, 6 s each, measures on the real recording's voiced frames")
    print(f"{'':20s} {'B1':>6s} {'B2':>6s} {'B3':>6s} {'CPP':>6s} {'harm2-6k':>9s} {'HF':>6s}")
    lt_real = np.mean([r[4] for r in R["real"]], 0); edges = R["real"][0][5]
    for nm in names:
        B = np.nanmedian(np.array([r[0] for r in R[nm]]), 0)
        print(f"{nm:20s} {B[0]:6.0f} {B[1]:6.0f} {B[2]:6.0f} {np.median([r[2] for r in R[nm]]):6.1f} {np.nanmedian([r[3] for r in R[nm]]):9.1f} {np.median([r[1] for r in R[nm]]):6.1f}")
    print("LTAS minus real (dB), 1/3-octave band centres:")
    cen = np.sqrt(edges[:-1] * edges[1:])
    print(" " * 20 + " ".join(f"{c / 1000:5.1f}" if c >= 1000 else f"{c:5.0f}" for c in cen))
    for nm in names[1:]:
        lt = np.mean([r[4] for r in R[nm]], 0)
        d = (lt - lt.mean()) - (lt_real - lt_real.mean())
        print(f"{nm:20s}" + " ".join(f"{x:+5.1f}" for x in d))


if __name__ == "__main__":
    main()
