"""Build the results package from data/rec_methods.json (run scripts/eval_recording_methods.py first).

Writes data/results/: ab_sequence.wav (original, then resynthesis, per segment), seg*_{original,synth}.wav,
envelopes.png, methods.png, results.md.
usage: python scripts/make_results.py <wav> <t0> <t1> [n_segments]
"""
import json
import sys

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from diff_chimera.fitting import SR, WIN, harmonic_levels, refine_f0
from diff_chimera.harmonics import harmonic_db
from fit_recording import pick_segments

FS = 48000
METHODS = ["A gradient", "D encoder only", "C encoder+refine+EQ", "E encoder+refine"]
BEST, BEST_IDX = "E encoder+refine", 3
INK, ACC, WARM, MUTED = "#1f2a30", "#14877d", "#d9822b", "#6b7a84"


def fade(x, ms=30):
    n = int(FS * ms / 1000)
    x = x.copy(); x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n)
    return x


def loud(x, peak=0.5):
    return x / (np.abs(x).max() + 1e-9) * peak


def main():
    a = sys.argv[1:]
    wav, t0, t1 = a[0], float(a[1]), float(a[2])
    n = int(a[3]) if len(a) > 3 else 8
    R = json.load(open("data/rec_methods.json"))
    fits, score = R["fits"], R["score"]
    y16, _ = librosa.load(wav, sr=SR, mono=True); y16 /= np.abs(y16).max() + 1e-9
    y48, _ = librosa.load(wav, sr=FS, mono=True)
    segs = pick_segments(y16, t0, t1, n)
    gap = np.zeros(int(0.15 * FS)); gap2 = np.zeros(int(0.5 * FS))
    seq, rows = [], []
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.2), sharey=False)
    for i, (e, tc, f0c) in enumerate(segs):
        seg16 = y16[int(tc * SR) - WIN // 2: int(tc * SR) + WIN // 2]
        f0 = float(refine_f0(seg16, f0c))
        fq, db = harmonic_levels(seg16, f0)
        syn = np.fromfile(f"data/rec_methods/{BEST_IDX}_{i}.f32", dtype="<f4").astype(np.float64)
        s_x = fade(loud(syn[int(0.6 * FS): int(1.0 * FS)]))
        o_x = fade(loud(y48[int((tc - 0.2) * FS): int((tc + 0.2) * FS)]))
        sf.write(f"data/results/seg{i}_original.wav", o_x, FS); sf.write(f"data/results/seg{i}_synth.wav", s_x, FS)
        seq += [o_x, gap, s_x, gap2]
        # envelope comparison (gain/tilt removed)
        _, ds = harmonic_db(syn, f0, f_max=3500.0)
        k = min(len(ds), len(db)); fqk = np.asarray(fq[:k]); x = np.log2(fqk / f0)
        A = np.stack([np.ones_like(x), x], 1); sol, *_ = np.linalg.lstsq(A, np.asarray(db[:k]) - ds[:k], rcond=None)
        syn_al = ds[:k] + A @ sol; rms = float(np.sqrt(np.mean((db[:k] - syn_al) ** 2)))
        c = ax[i // 4][i % 4]; c.plot(fqk, db[:k] - np.mean(db[:k]), "o", ms=4, color=WARM, label="recording")
        c.plot(fqk, syn_al - np.mean(db[:k]), "-", lw=2, color=ACC, label="FDTD resynthesis")
        c.set_title(f"t={tc:.2f}s  f0={f0:.0f} Hz  err {rms:.1f} dB", fontsize=10, color=INK); c.set_xlabel("Hz", fontsize=9)
        c.spines[["top", "right"]].set_visible(False); c.tick_params(labelsize=8); c.grid(alpha=.2)
        fr = fits[i][BEST]
        rows.append((tc, f0, rms, fr["formants"], fr["artic"], fr["at_limit"]))
    ax[0][0].legend(fontsize=8, frameon=False); fig.suptitle("Recording vs real-voice resynthesis: harmonic envelope (gain and tilt removed)", color=INK, fontsize=12)
    fig.tight_layout(); fig.savefig("data/results/envelopes.png", dpi=110); plt.close(fig)
    sf.write("data/results/ab_sequence.wav", np.concatenate(seq), FS)

    # method comparison
    fig, c = plt.subplots(figsize=(7.5, 3.6))
    means = [np.mean(score[m]["affine"]) for m in METHODS]
    bars = c.barh(METHODS[::-1], means[::-1], color=[ACC if m == BEST else "#a9b6bd" for m in METHODS[::-1]])
    for b, v in zip(bars, means[::-1]): c.text(v + .05, b.get_y() + b.get_height() / 2, f"{v:.2f} dB", va="center", fontsize=9, color=INK)
    c.set_xlim(0, max(means) * 1.25); c.set_xlabel("mean error, real FDTD synth vs recording (8 segments)", fontsize=9)
    c.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig("data/results/methods.png", dpi=110); plt.close(fig)

    # markdown
    L = ["# Recording: fit results", "",
         f"Source: `{wav}`, 8 steady voiced stretches picked automatically between {t0:.1f}s and {t1:.0f}s (not hand-labelled; not all are vowels).",
         f"Best method: **{BEST}** (encoder proposals, then 60 steps of gradient refinement through the differentiable model + learned correction).", "",
         "## Method comparison (real FDTD voice vs recording, harmonics < 3.5 kHz)", "",
         "| method | affine (dB) | allowing 3 EQ shapes (dB) | params at a limit |", "|---|---|---|---|"]
    for m in METHODS:
        L.append(f"| {m} | {np.mean(score[m]['affine']):.2f} | {np.mean(score[m]['eq3']):.2f} | {score[m]['limits']} |")
    L += ["", "## Per-segment fit (best method)", "", "| t (s) | f0 (Hz) | err (dB) | F1/F2/F3 (Hz) | jaw | tongue x | tongue y | root | lip open | lip protr. | larynx | at limit |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tc, f0, rms, fm, ar, lim in rows:
        L.append(f"| {tc:.2f} | {f0:.0f} | {rms:.1f} | {'/'.join(map(str, fm))} | " + " | ".join(f"{ar[k]:.2f}" for k in ("jaw", "tb_x", "tb_y", "root", "lip_ap", "lip_prot", "larynx")) + f" | {', '.join(lim) or '-'} |")
    L += ["", "## Files", "", "- `ab_sequence.wav`: for each segment, the original excerpt (0.4 s), then the resynthesis (0.4 s).",
          "- `seg{i}_original.wav`, `seg{i}_synth.wav`: the same, one pair per segment (48 kHz).", "- `envelopes.png`, `methods.png`: figures.", "",
          "## Caveats", "",
          "- Steady-state vowel-like stretches only: no consonants, timing or prosody. The resynthesis is not a usable voice clone.",
          "- Articulator values have no ground truth on a real recording; jaw, tongue root and lip protrusion are poorly determined (see the synthetic tests).",
          "- t=0.35 s and t=3.86 s fit badly for every method (7-8 dB): a model limit, cause not established.",
          "- Differences between methods of a few tenths of a dB over 8 segments are within noise."]
    open("data/results/results.md", "w").write("\n".join(L) + "\n")
    print(f"wrote data/results/ (ab_sequence.wav {sum(len(s) for s in seq) / FS:.1f}s, envelopes.png, methods.png, results.md)")


if __name__ == "__main__":
    main()
