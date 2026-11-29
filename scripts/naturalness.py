"""Naturalness MOS (torchaudio SQUIM_SUBJECTIVE: trained on BVCC (VoiceMOS, human naturalness ratings of synthetic speech)
and DAPS; weights CC BY-NC 4.0, research use). It scores a clip against a clean non-matching reference; we average
over 4 fixed clean LibriTTS-R clips.

usage: python scripts/naturalness.py baseline            (real recordings, engine, TTS stage A / v5, S2S resynthesis)
       python scripts/naturalness.py <glob> [<glob> ...]  (mean MOS of each glob's wav files)
"""
import glob
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly

DEV = "cuda"


def to16(y, sr):
    if sr == 16000:
        return y
    if sr == 24000:
        return resample_poly(y, 2, 3)
    if sr == 48000:
        return resample_poly(y, 1, 3)
    return resample_poly(y, 16000, sr)


class NMOS:
    def __init__(self, refs=None):
        self.m = torchaudio.pipelines.SQUIM_SUBJECTIVE.get_model().to(DEV).eval()
        refs = refs or sorted(glob.glob("data/corpora/libritts_r_full/LibriTTS_R/test-clean/*/*/*.wav"))[::400][:4]
        self.refs = []
        for p in refs:
            y, sr = sf.read(p, dtype="float32")
            self.refs.append(torch.tensor(to16(y, sr)[: 16000 * 6].astype(np.float32), device=DEV)[None])

    @torch.no_grad()
    def __call__(self, y, sr=24000):
        x = torch.tensor(to16(np.asarray(y, np.float32), sr).astype(np.float32), device=DEV)[None]
        x = x / (x.abs().max() + 1e-9) * 0.6
        return float(np.mean([self.m(x, r).item() for r in self.refs]))

    def files(self, paths):
        out = []
        for p in paths:
            y, sr = sf.read(p, dtype="float32")
            out.append(self(y if y.ndim == 1 else y.mean(1), sr))
        return out


def main():
    nm = NMOS()
    if sys.argv[1:] == ["baseline"]:
        sets = {
            "real recordings (unseen speakers)": sorted(glob.glob("data/examples/imitate/ref*.wav")) + sorted(glob.glob("data/voice_ae_samples/v3/input_*.wav")),
            "engine FDTD (rule planner)": sorted(glob.glob("data/eval_tts/engine_FDTD/s*.wav"))[:24],
            "TTS stage A (torch)": sorted(glob.glob("data/eval_tts/torch_planner/s*.wav"))[:24],
            "TTS v5 (torch)": sorted(glob.glob("data/eval_tts/torch_planner_stageB_v5/s*.wav"))[:24],
            "S2S resynthesis, voice AE v3": sorted(glob.glob("data/examples/imitate/resyn*.wav")) + sorted(glob.glob("data/voice_ae_samples/v3/step0999_*.wav")),
            "imitation TTS, voice AE v3": sorted(glob.glob("data/examples/imitate/tts*.wav")),
        }
    else:
        sets = {g: sorted(glob.glob(g)) for g in sys.argv[1:]}
    for name, paths in sets.items():
        s = nm.files(paths)
        print(f"  {name:38s} MOS {np.mean(s):.2f} +- {np.std(s) / max(1, len(s)) ** 0.5:.2f} (n={len(s)})", flush=True)


if __name__ == "__main__":
    main()
