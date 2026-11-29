"""Voice autoencoder, stage 1: supervised on synthetic speech where the body and the state are known.

usage: python scripts/train_voice_ae.py [steps] [tag]     (env ZDIM: size of the voice latent, default 16)
Data: data/ds (male body) + data/ds_bodies (random male/female/child blends), with their WavLM features
(data/s2s/ssl_ds.npz, ssl_ds_bodies.npz). Targets per frame: 17 realized articulators, f0, abduction, breath gate; per
utterance: the body's 6 parameters (body.mix of the job's blend). Losses:
  state   articulators (normalised L1), log f0, abduction, gate (as train_s2s.py)
  geom    GeomNet v2 on (predicted articulators, predicted anatomy) vs on the true ones: sqrt-area and length L1
  body    normalised L1 on the 6 voice parameters
  prior   adversarial autoencoder: a critic between z and N(0, I) (hinge), the encoder pushed toward the prior
The voice encoder also gets the utterance's pitch statistics (median, 10-90% range of the voiced f0). Half the batch is
low-passed at 8 kHz (a 16 kHz recording's band) so the encoder cannot read the recording's bandwidth as a body cue.
Validation per group (male / female-like / child-like): articulators, f0, body parameter errors, and the resynthesis
log-mel distance to the FDTD audio through the body-conditioned renderer, next to the true state's (ceiling).
Writes data/voice_ae[_tag].pt.
"""
import glob
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from diff_chimera.body import ANATOMY, PRESETS, mix
from diff_chimera.geomnet import ENGINE_NAMES, load_geomnet
from diff_chimera.renderer import Renderer, load_calibration, mel_fn
from diff_chimera.s2s import MelFeatures, ssl_to_frames
from diff_chimera.voice_ae import VOICE_KEYS, VoiceAE, ZCritic, lowpass, pitch_stats, resynthesize, voice_norm
from train_s2s import augment, random_eq

DEV = "cuda"
BS = 16
W = dict(art=1.0, geom=1.0, f0=2.0, abd=5.0, gate=0.5, body=2.0, prior=0.05)
CALIB = "data/renderer_calib_v7.pt"


def load(ds, ssl_path):
    cols = json.load(open(f"{ds}/columns.json")); ix = {c: i for i, c in enumerate(cols)}
    tcols = [ix[f"x_{n}"] for n in ENGINE_NAMES] + [ix["src_f0"], ix["src_abduction"], ix["src_gate"]]
    man = {j["name"]: j for j in map(json.loads, open(f"{ds}/manifest.jsonl"))}
    z = np.load(ssl_path)
    sf_, so, sn = z["feats"], z["off"], z["names"]
    ssl_of = {str(n): (so[k], so[k + 1]) for k, n in enumerate(sn)}
    out = {"train": [], "val": [], "test": []}
    for f in sorted(glob.glob(f"{ds}/shard_*.npz")):
        d = np.load(f)
        fr_all, fo, au_all, ao = d["frames"], d["frame_off"], d["audio"], d["audio_off"]
        for k, name in enumerate(d["names"]):
            name = str(name); j = man[name]
            b = j["params"].get("body") if isinstance(j["params"].get("body"), dict) else {}
            body = mix(b.get("female", 0.0), b.get("child", 0.0))
            a, e = ssl_of[name]
            out[j["split"]].append(dict(name=name, tgt=fr_all[fo[k]:fo[k + 1], tcols].copy(), audio=au_all[ao[k]:ao[k + 1]].copy(),
                                        ssl=sf_[a:e], body=np.array([body[k2] for k2 in VOICE_KEYS], np.float32),
                                        group="child-like" if b.get("child", 0) >= 0.5 else ("female-like" if b.get("female", 0) >= 0.5 else "male-like")))
    return out


def batch(items, rng, train=True, max_frames=500):
    crops = []
    for it in items:
        F = len(it["tgt"])
        n = min(F, int(rng.integers(150, max_frames + 1))) if train else F
        r0 = int(rng.integers(0, F - n + 1)) if train else 0
        crops.append((it, r0, n))
    N = max(n for _, _, n in crops); B = len(crops)
    aud = torch.zeros(B, N * 240); tgt = torch.zeros(B, N, 20); mask = torch.zeros(B, N, dtype=torch.bool); ssl = torch.zeros(B, N, 768)
    for b, (it, r0, n) in enumerate(crops):
        a = torch.tensor(it["audio"][r0 * 240:(r0 + n) * 240].astype(np.float32)); aud[b, :len(a)] = a
        tgt[b, :n] = torch.tensor(it["tgt"][r0:r0 + n]); mask[b, :n] = True
        ssl[b, :n] = ssl_to_frames(torch.tensor(it["ssl"].astype(np.float32))[None], r0 + n)[0, r0:r0 + n]
    body = torch.tensor(np.stack([it["body"] for it, _, _ in crops]))
    return aud.to(DEV), tgt.to(DEV), mask.to(DEV), ssl.to(DEV), {k: body[:, i].to(DEV) for i, k in enumerate(VOICE_KEYS)}, N


def anat(body):
    return torch.stack([body[k] for k in ANATOMY], -1)[:, None, :]


def losses(st, z, body_p, tgt, mask, body_t, ae, geomnet):
    m = mask.float(); den = m.sum()
    fe = ae.frame
    L = {}
    L["art"] = (((st["x"] - tgt[..., :17]) / (fe.hi - fe.lo)).abs().mean(-1) * m).sum() / den
    gp, gt = geomnet(st["x"], anat(body_p)), geomnet(tgt[..., :17], anat(body_t))
    L["geom"] = (((gp["sqrt_area"] - gt["sqrt_area"].detach()).abs().mean(-1) + 0.5 * (gp["ph_len"] - gt["ph_len"].detach()).abs()
                  + 0.5 * (gp["or_len"] - gt["or_len"].detach()).abs()) * m).sum() / den
    L["f0"] = ((torch.log(st["f0"]) - torch.log(tgt[..., 17].clamp_min(30))).abs() * m).sum() / den
    L["abd"] = ((st["abduction"] - tgt[..., 18]).abs() * m).sum() / den
    L["gate"] = (Fn.binary_cross_entropy_with_logits(st["gate_logit"], tgt[..., 19].clamp(0, 1), reduction="none") * m).sum() / den
    L["body"] = (voice_norm(body_p) - voice_norm(body_t)).abs().mean()
    return L


@torch.no_grad()
def validate(ae, val, feats, geomnet, r, mel24, n_resynth=8):
    ae.eval(); rng = np.random.default_rng(0)
    acc = {}
    for i, it in enumerate(val):
        aud, tgt, mask, ssl, body_t, N = batch([it], rng, train=False)
        st, z, body_p = ae(feats(aud, N), ssl, pitch=pitch_stats(tgt[..., 17], tgt[..., 19] > 0.5))
        g = acc.setdefault(it["group"], {k: [] for k in ("art_cm", "f0_pct", "scale", "fold", "open_ph", "resynth", "ceiling")})
        g["art_cm"].append((st["x"] - tgt[..., :17]).abs().mean().item())
        v = tgt[..., 19] > 0.5
        g["f0_pct"].append(100 * ((st["f0"] - tgt[..., 17]).abs() / tgt[..., 17])[v].median().item() if v.any() else 0.0)
        g["scale"].append((body_p["scale"] - body_t["scale"]).abs().item())
        g["fold"].append((body_p["fold_length"] - body_t["fold_length"]).abs().item())
        g["open_ph"].append((body_p["open_phase"] - body_t["open_phase"]).abs().item())
        if len(g["resynth"]) < n_resynth:
            ref = mel24(aud[0])
            torch.manual_seed(0); y = resynthesize(r, st, body_p)[0][: aud.shape[1]]
            true = dict(x=tgt[..., :17], f0=tgt[..., 17], abduction=tgt[..., 18], gate=tgt[..., 19])
            torch.manual_seed(0); yt = resynthesize(r, true, body_t)[0][: aud.shape[1]]
            g["resynth"].append((mel24(y) - ref).abs().mean().item()); g["ceiling"].append((mel24(yt) - ref).abs().mean().item())
    ae.train()
    return {grp: {k: float(np.mean(v)) for k, v in d.items() if v} for grp, d in acc.items()}


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    a = load("data/ds", "data/s2s/ssl_ds.npz"); b = load("data/ds_bodies", "data/s2s/ssl_ds_bodies.npz")
    tr = a["train"] + b["train"]
    val = a["val"][:20] + b["val"][:60]
    print(f"{len(a['train'])} male + {len(b['train'])} varied-body train utterances; val {len(val)}", flush=True)
    import os
    zdim = int(os.environ.get("ZDIM", "16"))
    ae = VoiceAE(z_dim=zdim).to(DEV); critic = ZCritic(z_dim=zdim).to(DEV)
    # the frame encoder starts from the S2S step-1 encoder (same architecture plus the conditioning layer)
    try:
        sd = torch.load("data/s2s_encoder.pt", weights_only=False)["state"]
        missing = ae.frame.load_state_dict(sd, strict=False)
        print("frame encoder initialised from data/s2s_encoder.pt; new:", missing.missing_keys, flush=True)
    except FileNotFoundError:
        pass
    geomnet = load_geomnet("data/geomnet_body.pt").eval()
    for p in geomnet.parameters():
        p.requires_grad_(False)
    import os
    r = load_calibration(Renderer(geomnet=geomnet), CALIB if os.path.exists(CALIB) else "data/renderer_calib_v6.pt").to(DEV)
    feats = MelFeatures().to(DEV); mel24 = mel_fn()
    opt = torch.optim.AdamW(ae.parameters(), lr=3e-4, weight_decay=1e-2)
    optC = torch.optim.AdamW(critic.parameters(), lr=2e-4, betas=(0.5, 0.9))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(1); t0 = time.time(); best = float("inf")
    out = f"data/voice_ae{('_' + tag) if tag else ''}.pt"
    for step in range(steps):
        items = [tr[i] for i in rng.choice(len(tr), BS, replace=False)]
        aud, tgt, mask, ssl, body_t, N = batch(items, rng)
        a_in = augment(aud, rng)
        lp = torch.tensor(rng.random(len(items)) < 0.5, device=DEV)[:, None]
        a_in = torch.where(lp, lowpass(a_in), a_in)
        mel = random_eq(feats(a_in, N), rng)
        st, z, body_p = ae(mel, ssl, mask, pitch=pitch_stats(tgt[..., 17], (tgt[..., 19] > 0.5) & mask))
        # critic: N(0, I) is "real", the encoder's z "fake"
        lc = torch.relu(1 - critic(torch.randn_like(z))).mean() + torch.relu(1 + critic(z.detach())).mean()
        optC.zero_grad(); lc.backward(); optC.step()
        L = losses(st, z, body_p, tgt, mask, body_t, ae, geomnet)
        L["prior"] = -critic(z).mean()
        loss = sum(W[k] * L[k] for k in W)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0); opt.step(); sched.step()
        if step % 200 == 0:
            print(f"  step {step:5d} " + " ".join(f"{k} {v.item():.4f}" for k, v in L.items()) + f" | critic {lc.item():.3f} | z mean {z.mean().item():+.2f} sd {z.std().item():.2f} ({time.time() - t0:.0f}s)", flush=True)
        if (step + 1) % 2000 == 0 or step == steps - 1:
            ev = validate(ae, val, feats, geomnet, r, mel24)
            for g, d in sorted(ev.items()):
                print(f"  [val {g:11s}] " + " ".join(f"{k} {v:.4f}" for k, v in d.items()), flush=True)
            score = float(np.mean([d["resynth"] for d in ev.values() if "resynth" in d]))
            if score < best:
                best = score
                torch.save(dict(state=ae.state_dict(), z_dim=ae.z_dim, n_pitch=ae.n_pitch, val=ev, step=step), out)
                print(f"  saved {out} (mean resynthesis log-mel {score:.4f})", flush=True)


if __name__ == "__main__":
    main()
