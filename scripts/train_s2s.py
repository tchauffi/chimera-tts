"""Speech-to-speech step 1: train the encoder (s2s.py) on the paired FDTD dataset against the voice's true realized state.

usage: python scripts/train_s2s.py [steps] [tag] [nossl]
Inputs: log-mel of the FDTD audio (+ WavLM features, data/s2s/ssl_ds.npz, unless "nossl"), random 1.5-5 s crops,
augmented with a random smooth EQ and background noise (for the step to real recordings).
Targets (data/ds frames): the 17 realized articulators, f0, abduction, breath gate, and the 36 exact tube areas (through
the frozen GeomNet). Validation (val split): per-quantity errors and the resynthesis log-mel distance against the FDTD
audio, next to the same distance with the true state (the ceiling of this path). Writes data/s2s_encoder[_tag].pt.
"""
import glob
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from diff_chimera.geomnet import ENGINE_NAMES, load_geomnet
from diff_chimera.renderer import Renderer, load_calibration, mel_fn
from diff_chimera.s2s import MelFeatures, S2SEncoder, resynthesize, ssl_to_frames

DEV = "cuda"
BS = 16


def load(split_names):
    cols = json.load(open("data/ds/columns.json")); ix = {c: i for i, c in enumerate(cols)}
    tcols = [ix[f"x_{n}"] for n in ENGINE_NAMES] + [ix["src_f0"], ix["src_abduction"], ix["src_gate"]]
    acols = [ix[f"ph_area_{i}"] for i in range(18)] + [ix[f"or_area_{i}"] for i in range(18)]
    man = {j["name"]: j for j in map(json.loads, open("data/ds/manifest.jsonl"))}
    z = np.load("data/s2s/ssl_ds.npz")
    sf_, so, sn = z["feats"], z["off"], z["names"]
    ssl_of = {str(n): (so[k], so[k + 1]) for k, n in enumerate(sn)}
    out = {s: [] for s in split_names}
    for f in sorted(glob.glob("data/ds/shard_*.npz")):
        d = np.load(f)
        fr_all, fo, au_all, ao = d["frames"], d["frame_off"], d["audio"], d["audio_off"]
        for k, name in enumerate(d["names"]):
            name = str(name); sp = man[name]["split"]
            if sp not in out:
                continue
            fr = fr_all[fo[k]:fo[k + 1]]
            a, b = ssl_of[name]
            out[sp].append(dict(name=name, lang=man[name]["lang"], tgt=fr[:, tcols].copy(), area=fr[:, acols].copy(),
                                audio=au_all[ao[k]:ao[k + 1]].copy(), ssl=sf_[a:b]))
    return out


def batch(items, rng, train=True, max_frames=500):
    crops = []
    for it in items:
        F = len(it["tgt"])
        n = min(F, int(rng.integers(150, max_frames + 1))) if train else F
        r0 = int(rng.integers(0, F - n + 1)) if train else 0
        crops.append((it, r0, n))
    N = max(n for _, _, n in crops); B = len(crops)
    aud = torch.zeros(B, N * 240); tgt = torch.zeros(B, N, 20); area = torch.zeros(B, N, 36); mask = torch.zeros(B, N, dtype=torch.bool)
    ssl = torch.zeros(B, N, 768)
    for b, (it, r0, n) in enumerate(crops):
        a = torch.tensor(it["audio"][r0 * 240:(r0 + n) * 240].astype(np.float32)); aud[b, :len(a)] = a
        tgt[b, :n] = torch.tensor(it["tgt"][r0:r0 + n]); area[b, :n] = torch.tensor(it["area"][r0:r0 + n]); mask[b, :n] = True
        h = torch.tensor(it["ssl"].astype(np.float32))[None]
        ssl[b, :n] = ssl_to_frames(h, r0 + n)[0, r0:r0 + n]
    return aud.to(DEV), tgt.to(DEV), area.to(DEV), mask.to(DEV), ssl.to(DEV), N


def augment(aud, rng):
    """Background noise at 25-60 dB SNR on half the batch (EQ is applied on the mel)."""
    B = aud.shape[0]
    snr = torch.tensor(rng.uniform(25, 60, B), device=DEV, dtype=torch.float32)
    on = torch.tensor(rng.random(B) < 0.5, device=DEV)
    rms = aud.pow(2).mean(1, keepdim=True).sqrt()
    noise = torch.randn_like(aud) * rms * (10 ** (-snr / 20))[:, None]
    return torch.where(on[:, None], aud + noise, aud)


def random_eq(mel, rng):
    B, _, M = mel.shape
    k = torch.arange(M, device=DEV, dtype=torch.float32) / M
    eq = torch.zeros(B, M, device=DEV)
    for j in range(1, 5):
        amp = torch.tensor(rng.normal(0, 0.35 / j, B), device=DEV, dtype=torch.float32)
        ph = torch.tensor(rng.uniform(0, 2 * math.pi, B), device=DEV, dtype=torch.float32)
        eq = eq + amp[:, None] * torch.cos(math.pi * j * k[None] + ph[:, None])
    return mel + eq[:, None, :]


def losses(st, tgt, area, mask, enc, geomnet):
    m = mask.float(); den = m.sum()
    L = {}
    L["art"] = (((st["x"] - tgt[..., :17]) / (enc.hi - enc.lo)).abs().mean(-1) * m).sum() / den
    g = geomnet(st["x"])
    L["area"] = ((torch.sqrt(g["area"].clamp_min(0) + 1e-4) - torch.sqrt(area.clamp_min(0) + 1e-4)).abs().mean(-1) * m).sum() / den
    L["f0"] = ((torch.log(st["f0"]) - torch.log(tgt[..., 17].clamp_min(30))).abs() * m).sum() / den
    L["abd"] = ((st["abduction"] - tgt[..., 18]).abs() * m).sum() / den
    L["gate"] = (Fn.binary_cross_entropy_with_logits(st["gate_logit"], tgt[..., 19].clamp(0, 1), reduction="none") * m).sum() / den
    return L


W = dict(art=1.0, area=1.0, f0=2.0, abd=5.0, gate=0.5)


@torch.no_grad()
def validate(enc, va, feats, geomnet, r, mel24, n_resynth=24):
    enc.eval()
    rng = np.random.default_rng(0)
    acc = {k: [] for k in ("art_cm", "area_cm2", "f0_pct", "gate", "abd")}
    resyn, ceil = [], []
    for i, it in enumerate(va):
        aud, tgt, area, mask, ssl, N = batch([it], rng, train=False)
        st = enc(feats(aud, N), ssl if enc.use_ssl else None)
        acc["art_cm"].append((st["x"] - tgt[..., :17]).abs().mean().item())
        acc["area_cm2"].append((geomnet(st["x"])["area"] - area).abs().mean().item())
        v = tgt[..., 19] > 0.5
        acc["f0_pct"].append(100 * ((st["f0"] - tgt[..., 17]).abs() / tgt[..., 17])[v].median().item() if v.any() else 0)
        acc["gate"].append((st["gate"] - tgt[..., 19]).abs().mean().item())
        acc["abd"].append((st["abduction"] - tgt[..., 18]).abs().mean().item())
        if i < n_resynth:
            torch.manual_seed(0)
            y = resynthesize(r, st)[0][: aud.shape[1]]
            true = dict(x=tgt[..., :17], f0=tgt[..., 17], abduction=tgt[..., 18], gate=tgt[..., 19])
            torch.manual_seed(0)
            yt = resynthesize(r, true)[0][: aud.shape[1]]
            ref = mel24(aud[0])
            resyn.append((mel24(y) - ref).abs().mean().item()); ceil.append((mel24(yt) - ref).abs().mean().item())
    enc.train()
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out["resynth_logmel"] = float(np.mean(resyn)); out["true_state_logmel"] = float(np.mean(ceil))
    return out


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    use_ssl = not (len(sys.argv) > 3 and sys.argv[3] == "nossl")
    data = load(["train", "val"])
    tr, va = data["train"], data["val"][:60]
    print(f"{len(tr)} train / {len(va)} val utterances, ssl {use_ssl}", flush=True)
    enc = S2SEncoder(use_ssl=use_ssl).to(DEV)
    geomnet = load_geomnet().to(DEV).eval()
    for p in geomnet.parameters():
        p.requires_grad_(False)
    r = load_calibration(Renderer(geomnet=geomnet), "data/renderer_calib_v6.pt").to(DEV)
    feats = MelFeatures().to(DEV); mel24 = mel_fn()
    opt = torch.optim.AdamW(enc.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(1); t0 = time.time(); best = float("inf")
    out = f"data/s2s_encoder{('_' + tag) if tag else ''}.pt"
    for step in range(steps):
        items = [tr[i] for i in rng.choice(len(tr), BS, replace=False)]
        aud, tgt, area, mask, ssl, N = batch(items, rng)
        mel = random_eq(feats(augment(aud, rng), N), rng)
        st = enc(mel, ssl if use_ssl else None, mask)
        L = losses(st, tgt, area, mask, enc, geomnet)
        loss = sum(W[k] * L[k] for k in W)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt.step(); sched.step()
        if step % 200 == 0:
            print(f"  step {step:5d} " + " ".join(f"{k} {v.item():.4f}" for k, v in L.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
        if (step + 1) % 1000 == 0 or step == steps - 1:
            ev = validate(enc, va, feats, geomnet, r, mel24)
            print("  [val] " + " ".join(f"{k} {v:.4f}" for k, v in ev.items()), flush=True)
            if ev["area_cm2"] < best:
                best = ev["area_cm2"]
                torch.save(dict(state=enc.state_dict(), config=dict(use_ssl=use_ssl), val=ev, step=step), out)
                print(f"  saved {out}", flush=True)


if __name__ == "__main__":
    main()
