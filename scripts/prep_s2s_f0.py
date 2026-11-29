"""f0 and voicing of the real recordings (data/s2s/ssl_real.npz) with librosa's pYIN, on the encoder's 100 Hz state rows.

usage: python scripts/prep_s2s_f0.py [real|multi|more|lttr|vocalset]   (vocalset: pitch ceiling 1100 Hz, singing)      -> data/s2s/f0_<which>.npz (f0 [N] Hz with NaN when unvoiced, vprob [N], off [n+1])
Row k of an utterance sits at (k + 1) * 10 ms; an utterance of S samples at 24 kHz has S // 240 rows.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
from scipy.signal import resample_poly


FMAX = 450


def track(y24):
    y16 = resample_poly(y24.astype(np.float32), 2, 3)
    f0, vflag, vprob = librosa.pyin(y16, fmin=60, fmax=FMAX, sr=16000, frame_length=1024, hop_length=160, center=True)
    n = len(y24) // 240
    f0, vprob = f0[1:n + 1], vprob[1:n + 1]          # pYIN frame j is centred at j*10 ms; row k at (k+1)*10 ms
    if len(f0) < n:
        f0 = np.pad(f0, (0, n - len(f0)), constant_values=np.nan); vprob = np.pad(vprob, (0, n - len(vprob)))
    return f0.astype(np.float32), vprob.astype(np.float32)


def main():
    global FMAX
    which = sys.argv[1] if len(sys.argv) > 1 else "real"
    if which == "vocalset":
        FMAX = 1100
    z = np.load(f"data/s2s/ssl_{which}.npz")
    au, ao = z["audio"], z["audio_off"]
    clips = [au[ao[k]:ao[k + 1]] for k in range(len(ao) - 1)]
    t0 = time.time()
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(track, clips, chunksize=8))
    f0 = np.concatenate([r[0] for r in res]); vp = np.concatenate([r[1] for r in res])
    off = np.cumsum([0] + [len(r[0]) for r in res])
    np.savez(f"data/s2s/f0_{which}.npz", f0=f0, vprob=vp, off=off, names=z["names"])
    v = ~np.isnan(f0)
    print(f"{len(res)} utterances, {off[-1]} rows, voiced {100 * v.mean():.1f}%, median f0 {np.nanmedian(f0):.1f} Hz "
          f"(5-95%: {np.nanpercentile(f0, 5):.0f}-{np.nanpercentile(f0, 95):.0f}) -> data/s2s/f0_{which}.npz ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
