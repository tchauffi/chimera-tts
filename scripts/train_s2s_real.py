"""Speech-to-speech step 2: fine-tune the encoder on real recordings by analysis-by-synthesis through the frozen physics.

usage: python scripts/train_s2s_real.py [steps] [tag] [weights, e.g. mel=1,ssl=1,f0=2,anchor=0.3,smooth=0.1]
real audio -> encoder (from data/s2s_encoder.pt) -> state -> GeomNet + calibrated renderer (frozen) -> audio. Losses:
  mel     log-mel L1 against the input (RMS-normalised, shared floor 50 dB below the input's peak; as in stage B)
  ssl     WavLM layer-6 feature matching against the input's (layer-normalised L1): text-free content loss
  f0      log f0 L1 against pYIN on voiced frames (data/s2s/f0_real.npz)
  anchor  L1 to the frozen step-1 encoder's state on the same input (keeps the articulation in the physical range it
          learned on the FDTD voice); smooth: second differences of the articulators
Data: data/s2s/ssl_real.npz (MLS French male + LibriTTS-R male); 5% of utterances and the TTS test utterances held out.
Env: LR (default 2e-5), ACC (gradient accumulation, default 2), VAL_EVERY (default 250).
Writes data/s2s_encoder_real_<tag>.pt (best validation mel + ssl) and audio snapshots to data/s2s_samples/<tag>/.
"""
import copy
import hashlib
import html
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.utils.checkpoint
import torchaudio
from transformers import AutoModel

from diff_chimera.geomnet import load_geomnet
from diff_chimera.renderer import Renderer, load_calibration
from diff_chimera.s2s import SSL_LAYER, SSL_NAME, MelFeatures, load_s2s, resynthesize, ssl_to_frames

DEV = "cuda"
W = dict(mel=1.0, ssl=1.0, f0=2.0, anchor=0.3, smooth=0.1)
BS = 2
LR = float(os.environ.get("LR", "2e-5"))
ACC = int(os.environ.get("ACC", "2"))
VAL_EVERY = int(os.environ.get("VAL_EVERY", "250"))
MEL_FLOOR_DB = 50.0


def load_real():
    z = np.load("data/s2s/ssl_real.npz"); f = np.load("data/s2s/f0_real.npz")
    test_ids = {r["id"] for r in json.load(open("data/durations_mls_fr.json")) if r["test"]}
    # each z[...] access re-reads the whole array from the archive: load every array once
    names, audio, a_off, feats, s_off = z["names"], z["audio"], z["audio_off"], z["feats"], z["off"]
    F0, VP, f_off = f["f0"], f["vprob"], f["off"]
    items = []
    for k, name in enumerate(names):
        name = str(name)
        au = audio[a_off[k]:a_off[k + 1]].astype(np.float32)
        n = len(au) // 240
        uid = os.path.splitext(os.path.basename(name))[0]
        val = uid in test_ids or int(hashlib.md5(name.encode()).hexdigest(), 16) % 100 < 5
        items.append(dict(name=name, audio=au[: n * 240], ssl=feats[s_off[k]:s_off[k + 1]],
                          f0=F0[f_off[k]:f_off[k + 1]][:n], vprob=VP[f_off[k]:f_off[k + 1]][:n], split="val" if val else "train"))
    return [i for i in items if i["split"] == "train"], [i for i in items if i["split"] == "val"]


def crop_batch(items, rng, max_frames=300, train=True):
    crops = []
    for it in items:
        F = len(it["f0"])
        n = min(F, int(rng.integers(150, max_frames + 1))) if train else min(F, max_frames)
        r0 = int(rng.integers(0, F - n + 1)) if train else 0
        crops.append((it, r0, n))
    N = max(n for _, _, n in crops); B = len(crops)
    aud = torch.zeros(B, N * 240); ssl = torch.zeros(B, N, 768); f0 = torch.full((B, N), 100.0); vm = torch.zeros(B, N); mask = torch.zeros(B, N, dtype=torch.bool)
    for b, (it, r0, n) in enumerate(crops):
        aud[b, : n * 240] = torch.tensor(it["audio"][r0 * 240:(r0 + n) * 240])
        ssl[b, :n] = ssl_to_frames(torch.tensor(it["ssl"].astype(np.float32))[None], r0 + n)[0, r0:r0 + n]
        ff = it["f0"][r0:r0 + n]; v = (~np.isnan(ff)) & (it["vprob"][r0:r0 + n] > 0.5)
        f0[b, :n] = torch.tensor(np.nan_to_num(ff, nan=100.0)); vm[b, :n] = torch.tensor(v.astype(np.float32)); mask[b, :n] = True
    return aud.to(DEV), ssl.to(DEV), f0.to(DEV), vm.to(DEV), mask.to(DEV), N, [(it["name"], r0, n) for it, r0, n in crops]


class WavLMFeat(torch.nn.Module):
    """Differentiable WavLM layer features of 24 kHz audio (bf16 autocast), on the encoder's 100 Hz rows."""

    def __init__(self):
        super().__init__()
        self.m = AutoModel.from_pretrained(SSL_NAME).to(DEV).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.rs = torchaudio.transforms.Resample(24000, 16000).to(DEV)

    def forward(self, y24, n_frames):
        y = self.rs(y24)
        y = (y - y.mean(1, keepdim=True)) / (y.std(1, keepdim=True) + 1e-7)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.m(y, output_hidden_states=True).hidden_states[SSL_LAYER]
        return ssl_to_frames(h.float(), n_frames)


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    tag = sys.argv[2] if len(sys.argv) > 2 else "v1"
    if len(sys.argv) > 3:
        for kv in sys.argv[3].split(","):
            k, v = kv.split("="); W[k] = float(v)
    print("loss weights:", W, f"lr {LR}, batch {BS} x {ACC}", flush=True)
    tr, va = load_real()
    va = va[:16]
    print(f"{len(tr)} train / {len(va)} val recordings", flush=True)
    enc = load_s2s("data/s2s_encoder.pt"); enc.train()
    anchor = copy.deepcopy(enc).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    r = load_calibration(Renderer(geomnet=load_geomnet()), "data/renderer_calib_v6.pt").to(DEV)
    for p in r.parameters():
        p.requires_grad_(False)
    feats = MelFeatures().to(DEV)
    melspec = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=240, n_mels=80, f_min=40, f_max=12000, power=1.0).to(DEV)
    rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt() + 1e-9
    wl = WavLMFeat()
    lnorm = lambda h: torch.nn.functional.layer_norm(h, h.shape[-1:])
    span = (enc.hi - enc.lo)
    out_dir = f"data/s2s_samples/{tag}"; os.makedirs(out_dir, exist_ok=True)

    def run(aud, ssl, f0r, vm, mask, N, train=True):
        mel_in = feats(aud, N)
        st = enc(mel_in, ssl, mask)
        with torch.no_grad():
            sa = anchor(mel_in, ssl, mask)
        if train:  # recompute the renderer in the backward pass (its noise RNG is replayed)
            y = torch.utils.checkpoint.checkpoint(lambda x, f, a, g: resynthesize(r, dict(x=x, f0=f, abduction=a, gate=g)),
                                                  st["x"], st["f0"], st["abduction"], st["gate"], use_reentrant=False)
        else:
            y = resynthesize(r, st)
        y = y[:, : aud.shape[1]]
        m = mask.float(); den = m.sum()
        Mg, Mr = melspec(y / rms(y)), melspec(aud / rms(aud))
        floor = Mr.amax(dim=(1, 2), keepdim=True) * 10 ** (-MEL_FLOOR_DB / 20)
        L = dict(mel=(torch.log(Mg + floor) - torch.log(Mr + floor)).abs().mean())
        L["ssl"] = ((lnorm(wl(y, N)) - lnorm(ssl)).abs().mean(-1) * m).sum() / den
        L["f0"] = ((torch.log(st["f0"]) - torch.log(f0r)).abs() * vm * m).sum() / (vm * m).sum().clamp_min(1)
        L["anchor"] = ((((st["x"] - sa["x"]) / span).abs().mean(-1) + (torch.log(st["f0"]) - torch.log(sa["f0"])).abs()
                        + 2 * (st["abduction"] - sa["abduction"]).abs() + (st["gate"] - sa["gate"]).abs()) * m).sum() / den
        d2 = (st["x"][:, 2:] - 2 * st["x"][:, 1:-1] + st["x"][:, :-2]) / span
        L["smooth"] = (d2.abs().mean(-1) * m[:, 2:]).sum() / den
        return L, y

    def snapshot(label):
        enc.eval(); rows = []
        with torch.no_grad():
            for i, it in enumerate(va[:4]):
                aud, ssl, f0r, vm, mask, N, info = crop_batch([it], np.random.default_rng(0), max_frames=600, train=False)
                torch.manual_seed(0)
                _, y = run(aud, ssl, f0r, vm, mask, N, train=False)
                sf.write(f"{out_dir}/{label}_r{i + 1}.wav", (y[0] / (y[0].abs().max() + 1e-9) * 0.6).float().cpu().numpy(), 24000)
                ref = f"{out_dir}/input_r{i + 1}.wav"
                if not os.path.exists(ref):
                    sf.write(ref, (aud[0] / (aud[0].abs().max() + 1e-9) * 0.6).float().cpu().numpy(), 24000)
        enc.train()
        labels = sorted({f.rsplit("_", 1)[0] for f in os.listdir(out_dir) if f.endswith(".wav")}, key=lambda s: (s != "input", s))
        au = lambda p: f'<audio controls preload="none" src="{p}"></audio>' if os.path.exists(f"{out_dir}/{p}") else ""
        body = "".join(f"<tr><th>{html.escape(lb)}</th>" + "".join(f"<td>{au(f'{lb}_r{i + 1}.wav')}</td>" for i in range(4)) + "</tr>" for lb in labels)
        heads = "".join(f"<th>{html.escape(it['name'])}</th>" for it in va[:4])
        open(f"{out_dir}/index.html", "w").write(f"""<!doctype html><meta charset="utf-8"><title>S2S samples</title>
<style>body{{font:14px system-ui,sans-serif;margin:20px}} table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:4px}}
thead th{{font-weight:400;font-size:12px}} audio{{width:220px}}</style><h3>{html.escape(out_dir)}: real input (top) and its resynthesis through the physics</h3>
<table><thead><tr><th></th>{heads}</tr></thead><tbody>{body}</tbody></table>""")

    def validate():
        enc.eval(); acc = {k: [] for k in ("mel", "ssl", "f0", "anchor", "smooth")}
        with torch.no_grad():
            for it in va:
                aud, ssl, f0r, vm, mask, N, _ = crop_batch([it], np.random.default_rng(0), max_frames=600, train=False)
                torch.manual_seed(0)
                L, _ = run(aud, ssl, f0r, vm, mask, N, train=False)
                for k in acc:
                    acc[k].append(L[k].item())
        enc.train()
        return {k: float(np.mean(v)) for k, v in acc.items()}

    opt = torch.optim.AdamW(enc.parameters(), lr=LR, weight_decay=1e-4)
    rng = np.random.default_rng(0); t0 = time.time(); best = float("inf"); skipped = 0
    for step in range(steps):
        if step % VAL_EVERY == 0 or step == steps - 1:
            ev = validate()
            print("  [val] " + " ".join(f"{k} {v:.4f}" for k, v in ev.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
            snapshot(f"step{step:04d}")
            score = ev["mel"] + ev["ssl"]
            if score < best:
                best = score
                torch.save(dict(state=enc.state_dict(), config=dict(use_ssl=enc.use_ssl), val=ev, step=step), f"data/s2s_encoder_real_{tag}.pt")
                print(f"  saved data/s2s_encoder_real_{tag}.pt (val mel + ssl {score:.4f})", flush=True)
        opt.zero_grad()
        for _ in range(ACC):
            aud, ssl, f0r, vm, mask, N, info = crop_batch([tr[i] for i in rng.choice(len(tr), BS, replace=False)], rng)
            L, _ = run(aud, ssl, f0r, vm, mask, N)
            if not all(torch.isfinite(v) for v in L.values()):
                skipped += 1; print(f"  step {step}: non-finite loss on {[i[0] for i in info]}, skipped", flush=True); continue
            (sum(W[k] * L[k] for k in W) / ACC).backward()
        gn = torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        if not torch.isfinite(gn):
            skipped += 1; print(f"  step {step}: non-finite gradient, update skipped ({skipped})", flush=True); opt.zero_grad(); continue
        opt.step()
        if step % 50 == 0:
            print(f"  step {step:5d} " + " ".join(f"{k} {v.item():.4f}" for k, v in L.items()) + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
