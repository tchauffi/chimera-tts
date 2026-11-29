"""Train the enhancer (enhancer.py) on pairs (physics resynthesis, real recording) in Vocos's mel space.

usage: python scripts/train_enhancer.py [steps] [tag]
Env PAIRS: comma-separated pair files sampled equally (default data/enh/pairs.npz; add data/enh/tts_pairs.npz, the
planner's speech phone-aligned with real recordings, for the TTS domain); INIT: start from this enhancer; LR (2e-4).
Data: data/enh/pairs.npz (scripts/build_enhancer_data.py); train on the train split, validate on held-out files of seen
speakers (val) and on unseen speakers. 2.4 s crops, batch 16. Losses: log-mel L1 to the real recording, hinge
adversarial from a mel critic and feature matching (sharper than L1 alone, which over-smooths). Reports the validation
L1 of the enhanced mel next to the identity's (the physics output as is). Writes data/enhancer[_tag].pt.
"""
import sys
import time

import numpy as np
import torch

from diff_chimera.enhancer import Enhancer, MelCritic, level

DEV = "cuda"
BS, SEG = 16, 24000 * 12 // 5      # 2.4 s
W = dict(l1=1.0, adv=0.1, fm=1.0)


def main():
    from vocos import Vocos
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    import os
    srcs = []
    for path in os.environ.get("PAIRS", "data/enh/pairs.npz").split(","):
        z = np.load(path)
        src = dict(real=z["real"], synth=z["synth"], off=z["off"], Z=z["z"], dom=z["domain"], split=z["split"], name=os.path.basename(path))
        src["idx"] = {s: [k for k in range(len(src["split"])) if src["split"][k] == s and src["off"][k + 1] - src["off"][k] > SEG] for s in ("train", "val", "unseen")}
        print(src["name"], {s: len(v) for s, v in src["idx"].items()}, "pairs (train / val / unseen)", flush=True)
        srcs.append(src)
    fe = Vocos.from_pretrained("charactr/vocos-mel-24khz").feature_extractor.to(DEV)
    mel = lambda y: fe(level(y))
    cfg = dict(z_dim=int(srcs[0]["Z"].shape[1]), n_domains=max(2, max(int(S_["dom"].max()) for S_ in srcs) + 1))   # 0 MLS, 1 clean, 2 singing
    G = Enhancer(**cfg).to(DEV); D = MelCritic().to(DEV)
    if os.environ.get("INIT"):
        sd = torch.load(os.environ["INIT"], weights_only=False)["state"]
        e = sd["dom.weight"]
        if e.shape[0] < cfg["n_domains"]:  # a new domain (singing) starts as the clean-speech one
            sd["dom.weight"] = torch.cat([e, e[1:2].repeat(cfg["n_domains"] - e.shape[0], 1)], 0)
        G.load_state_dict(sd); print("initialised from", os.environ["INIT"], cfg, flush=True)
    lr = float(os.environ.get("LR", "2e-4"))
    print(f"enhancer {sum(p.numel() for p in G.parameters()) / 1e6:.1f} M parameters", flush=True)
    opt = torch.optim.AdamW(G.parameters(), lr=lr, betas=(0.8, 0.99), weight_decay=1e-4)
    optD = torch.optim.AdamW(D.parameters(), lr=2e-4, betas=(0.8, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.03)
    rng = np.random.default_rng(0)

    def batch(keys, rand=True, src=None):
        ys, yr, zz, dd = [], [], [], []
        for k in keys:
            S_ = src if src is not None else srcs[0]
            if isinstance(k, tuple):
                S_, k = srcs[k[0]], k[1]
            a, b = S_["off"][k], S_["off"][k + 1]
            s0 = int(rng.integers(a, b - SEG)) if rand else a
            ys.append(S_["synth"][s0:s0 + SEG].astype(np.float32)); yr.append(S_["real"][s0:s0 + SEG].astype(np.float32))
            zz.append(S_["Z"][k]); dd.append(S_["dom"][k])
        T = lambda x: torch.tensor(np.stack(x), device=DEV)
        return T(ys), T(yr), T(zz).float(), torch.tensor(dd, device=DEV)

    @torch.no_grad()
    def validate(keys, src):
        G.eval(); e, i0 = [], []
        for j in range(0, len(keys), 16):
            ys, yr, zz, dd = batch(keys[j:j + 16], rand=False, src=src)
            ms, mr = mel(ys), mel(yr)
            e.append((G(ms, zz, dd) - mr).abs().mean().item()); i0.append((ms - mr).abs().mean().item())
        G.train()
        return float(np.mean(e)), float(np.mean(i0))

    vals = [(S_, S_["idx"]["val"][:96]) for S_ in srcs] + [(S_, S_["idx"]["unseen"][::4][:96]) for S_ in srcs if S_["idx"]["unseen"]]
    t0 = time.time(); best = float("inf")
    out = f"data/enhancer{('_' + tag) if tag else ''}.pt"
    for step in range(steps):
        keys = []
        for _ in range(BS):
            q = int(rng.integers(len(srcs))); keys.append((q, int(rng.choice(srcs[q]["idx"]["train"]))))
        ys, yr, zz, dd = batch(keys)
        with torch.no_grad():
            ms, mr = mel(ys), mel(yr)
        me = G(ms, zz, dd)
        lr_, fr = D(mr); lf, _ = D(me.detach())
        ld = torch.relu(1 - lr_).mean() + torch.relu(1 + lf).mean()
        optD.zero_grad(); ld.backward(); optD.step()
        lf, ff = D(me)
        L = dict(l1=(me - mr).abs().mean(), adv=-lf.mean(), fm=sum((a.detach() - b).abs().mean() for a, b in zip(fr, ff)) / len(ff))
        loss = sum(W[k] * L[k] for k in W)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0:
            print(f"  step {step:5d} " + " ".join(f"{k} {v.item():.3f}" for k, v in L.items()) + f" | D {ld.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        if (step + 1) % 2500 == 0 or step == steps - 1:
            res = []
            for S_, keys_ in vals:
                ev, e0 = validate(keys_, S_); res.append(ev)
                split_ = "unseen" if keys_ and S_["split"][keys_[0]] == "unseen" else "val"
                print(f"  [{S_['name']} {split_}] enhanced L1 {ev:.3f} (identity {e0:.3f})", flush=True)
            eu = float(np.mean(res))
            if eu < best:
                best = eu
                torch.save(dict(state=G.state_dict(), config=cfg, step=step, val=ev, unseen=eu), out)
                print(f"  saved {out}", flush=True)


if __name__ == "__main__":
    main()
