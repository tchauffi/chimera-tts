"""Discriminator-style realism metrics: real speech vs engine renders, in WavLM embedding space.

usage: python scripts/realism_metrics.py [n_chunks]
Real: 10-word chunks cut from the aligned MLS speech (forced-alignment word times). Synthetic: the engine speaking
comparable 10-word texts under several settings. Reported per setting:
  * Frechet distance to the real set (PCA-64 of WavLM layer-6/12 mean embeddings): lower = closer to real speech
  * classifier realism score: logistic regression trained to separate real from the *defaults* renders; mean logit on
    held-out clips (higher = more real-like; real clips score high, defaults low by construction)
  * the classifier's held-out AUC for each setting vs real (saturates near 1.0 while a voice is obviously synthetic)
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy import linalg
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoFeatureExtractor

from tts_baseline import to_ipa

SPEAK = "./exporter/target/release/speak"
OUT = "data/realism"


def render(args):
    ipa, params = args
    out = f"{OUT}/tmp_{os.getpid()}.f32"
    cmd = [SPEAK, ipa, out] + (["--params", params] if params else [])
    subprocess.run(cmd, check=True, capture_output=True)
    return librosa.resample(np.fromfile(out, dtype="<f4"), orig_sr=48000, target_sr=16000)


class Embedder:
    def __init__(self, name="microsoft/wavlm-base-plus"):
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.m = AutoModel.from_pretrained(name).to("cuda").eval()

    @torch.inference_mode()
    def __call__(self, clips):
        out = []
        for y in clips:
            x = self.fe(y.astype(np.float32), sampling_rate=16000, return_tensors="pt").input_values.to("cuda")
            hs = self.m(x, output_hidden_states=True).hidden_states
            out.append(torch.cat([hs[6].mean(1), hs[12].mean(1)], 1)[0].cpu().numpy())
        return np.array(out)


def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs = linalg.sqrtm(s1 @ s2)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * np.real(cs)))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = [r for r in json.load(open("data/durations_mls_fr.json")) if not r["test"] and len(r["words"]) >= 10]
    rng.shuffle(rows)
    real, texts = [], []
    for r in rows[:n]:
        w = r["words"]; y, sr = sf.read(f"data/corpora/mls_french_male/{r['id']}.flac", dtype="float32")
        real.append(y[int(w[0]["start"] * sr): int(w[9]["end"] * sr)])
    for r in rows[n:2 * n]:  # different utterances: no pairing between real and synthetic clips
        texts.append(" ".join(w["word"] for w in r["words"][:10]))
    ipas = [to_ipa(t, "fr") for t in texts]
    uncon = json.load(open("data/probe/best.json"))["params"]; con = json.load(open("data/probe_dur/best.json"))["params"]
    settings = {"engine defaults": None, "duration-constrained optimum": con, "uniform slowdown (rate 0.65)": dict(rate=0.65), "unconstrained optimum": uncon}
    paths = {}
    for name, p in settings.items():
        paths[name] = None
        if p is not None:
            paths[name] = f"{OUT}/{name.split()[0]}.json"; json.dump(p, open(paths[name], "w"))
    print(f"{len(real)} real chunks (mean {np.mean([len(x) for x in real]) / 16000:.1f}s); rendering {len(ipas)} texts x {len(settings)} settings...", flush=True)
    synth = {}
    with ProcessPoolExecutor(14) as ex:
        for name in settings:
            synth[name] = list(ex.map(render, [(i, paths[name]) for i in ipas], chunksize=4))
    emb = Embedder()
    E = {"real": emb(real)}
    for name in settings:
        E[name] = emb(synth[name])
    np.savez(f"{OUT}/embeddings.npz", **{k.replace(' ', '_'): v for k, v in E.items()})
    allE = np.vstack(list(E.values()))
    pca = PCA(64, random_state=0).fit(allE)
    P = {k: pca.transform(v) for k, v in E.items()}
    print(f"\n{'condition':32s} {'Frechet dist to real':>22s} {'realism score':>15s} {'AUC vs real':>13s}")
    half = len(real) // 2
    sc = StandardScaler().fit(np.vstack([E["real"][:half], E["engine defaults"][:half]]))
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(np.vstack([E["real"][:half], E["engine defaults"][:half]])), [1] * half + [0] * half)
    for name in ["real"] + list(settings):
        held = E[name][half:]
        score = float(clf.decision_function(sc.transform(held)).mean())
        fd = frechet(P["real"], P[name]) if name != "real" else 0.0
        if name == "real": auc = float("nan")
        else: auc = roc_auc_score([1] * (len(real) - half) + [0] * len(held), clf.decision_function(sc.transform(np.vstack([E["real"][half:], held]))))
        print(f"{name:32s} {fd:22.1f} {score:15.2f} {auc:13.3f}")


if __name__ == "__main__":
    main()
