"""Stage A: distil the rule-based CHIMERA planner into the neural planner (planner.py).

usage: python scripts/train_planner.py [epochs]
Teacher-forced segment durations during training. Losses: log-duration; the effective articulator targets (the blend the
engine computes from value/weight); the realized articulators through ArticDynamics; the glottis state (gate, log f0,
abduction, closure) through SourceDynamics. Validation reports these with the planner's own predicted durations.
Writes data/planner.pt.
"""
import random
import sys
import time

import numpy as np
import torch

from diff_chimera.planner import N_CTRL, Planner
from diff_chimera.renderer import CTRL_HZ, ArticDynamics, SourceDynamics

DEV = "cuda"
BASE_ABD, PRESS = 0.0022, 7.2


def batch(items, vocab_idx):
    B = len(items); S = max(len(d["tok"]) for d in items); F = max(len(d["t"]) for d in items)
    L = lambda: torch.zeros(B, S, dtype=torch.long, device=DEV)
    seg = dict(tok=L(), kind=L(), stress=L(), flags=torch.zeros(B, S, 3, device=DEV), mask=torch.zeros(B, S, dtype=torch.bool, device=DEV),
               params=torch.tensor([d["params"] for d in items], dtype=torch.float32, device=DEV))
    durs = torch.zeros(B, S, device=DEV)
    t = torch.zeros(B, F, device=DEV); fmask = torch.zeros(B, F, device=DEV)
    tg = {k: torch.zeros(B, F, n, device=DEV) for k, n in (("cmd_v", N_CTRL), ("cmd_w", N_CTRL), ("x", 17), ("src", 5))}
    for b, d in enumerate(items):
        n = len(d["tok"]); f = len(d["t"])
        seg["tok"][b, :n] = torch.tensor([vocab_idx.get(s, 0) for s in d["tok"]]); seg["kind"][b, :n] = torch.tensor(d["kinds"])
        seg["stress"][b, :n] = torch.tensor(d["stress"]); seg["flags"][b, :n] = torch.tensor(d["flags"]); seg["mask"][b, :n] = True
        durs[b, :n] = torch.tensor(d["durs"])
        t[b, :f] = torch.tensor(d["t"]); fmask[b, :f] = 1
        t[b, f:] = torch.tensor(d["t"][-1]) + 0.01 * torch.arange(1, F - f + 1)
        for k in tg:
            tg[k][b, :f] = torch.tensor(d[k])
            tg[k][b, f:] = tg[k][b, f - 1]
    return seg, durs, t, fmask, tg, torch.tensor([d["t_start"] for d in items], device=DEV), torch.tensor([d["base_f0"] for d in items], device=DEV)


def losses(planner, dyn, items, vocab_idx, teacher=True):
    seg, durs, t, fmask, tg, t0, base_f0 = batch(items, vocab_idx)
    h, logd = planner.encode(seg)
    d_use = durs if teacher else torch.exp(logd)
    v, w = planner.decode(h, seg, d_use, t, t_start=float(t0[0]))  # all jobs start at the same t0 (0.11 s)
    m = seg["mask"]
    l_dur = ((logd - torch.log(durs.clamp_min(1e-3))).abs() * m).sum() / m.sum()
    base = dyn.neutral.expand_as(v[..., :17])
    eff_p = dyn.target(v[..., :17], w[..., :17], base); eff_t = dyn.target(tg["cmd_v"][..., :17], tg["cmd_w"][..., :17], base)
    fm = fmask[..., None]
    l_eff = ((eff_p - eff_t).abs() * fm).sum() / (fm.sum() * 17)
    steps = torch.round(t[0] * CTRL_HZ).long()
    x_p = dyn(v[..., :17], w[..., :17], steps)
    l_x = ((x_p - tg["x"]).abs() * fm).sum() / (fm.sum() * 17)
    # glottis state through the source path (each utterance has its own base f0)
    sd = SourceDynamics(BASE_ABD, PRESS, 110.0)
    cmd = {f"{c}_v": v[..., 17 + i] for i, c in enumerate(("abduction", "closure", "breath", "f0"))} | {f"{c}_w": w[..., 17 + i] for i, c in enumerate(("abduction", "closure", "breath", "f0"))}
    sd.base_f0 = base_f0[:, None]
    o = sd(cmd)
    f0_t, abd_t, clo_t, gate_t = tg["src"][..., 0], tg["src"][..., 1], tg["src"][..., 2], tg["src"][..., 4]
    l_src = ((torch.log(o["f0"].clamp_min(30)) - torch.log(f0_t.clamp_min(30))).abs() * 10 + (o["gate"] - gate_t).abs() * 2 + (o["abduction"] - abd_t).abs() * 5 + (o["closure"] - clo_t).abs()) * fmask
    l_src = l_src.sum() / fmask.sum()
    stats = dict(dur_ms=float(((torch.exp(logd) - durs).abs() * m).sum() / m.sum() * 1000), x_cm=float(l_x), eff_cm=float(l_eff),
                 gate=float(((o["gate"] - gate_t).abs() * fmask).sum() / fmask.sum()),
                 f0_pct=float((((o["f0"] - f0_t).abs() / f0_t.clamp_min(30)) * fmask).sum() / fmask.sum() * 100))
    return l_dur + l_eff + 2 * l_x + l_src, stats


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    D = torch.load("data/planner_data.pt", weights_only=False)
    vocab, data = D["vocab"], D["data"]
    tr = [d for d in data if d["split"] == "train"]; va = [d for d in data if d["split"] == "val"]
    print(f"{len(tr)} train / {len(va)} val utterances, vocabulary {len(vocab)}", flush=True)
    planner = Planner(vocab).to(DEV); vocab_idx = planner.vocab
    dyn = ArticDynamics().to(DEV)
    opt = torch.optim.AdamW(planner.parameters(), lr=3e-4, weight_decay=1e-4)
    bs = 16; steps_per = len(tr) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=epochs * steps_per, pct_start=0.05)
    t0 = time.time(); best = 1e9
    for ep in range(epochs):
        planner.train(); random.Random(ep).shuffle(tr)
        for i in range(steps_per):
            loss, _ = losses(planner, dyn, tr[i * bs:(i + 1) * bs], vocab_idx)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0); opt.step(); sched.step()
        planner.eval()
        with torch.no_grad():
            st_t = [losses(planner, dyn, va[i:i + bs], vocab_idx, teacher=True)[1] for i in range(0, len(va), bs)]
            st_p = [losses(planner, dyn, va[i:i + bs], vocab_idx, teacher=False)[1] for i in range(0, len(va), bs)]
        avg = lambda st: {k: round(float(np.mean([s[k] for s in st])), 3) for k in st[0]}
        a_t, a_p = avg(st_t), avg(st_p)
        print(f"  epoch {ep:2d} loss {loss.item():.3f} | val teacher-forced durations {a_t} | val predicted durations: x {a_p['x_cm']} cm, gate {a_p['gate']}, f0 {a_p['f0_pct']}% ({time.time() - t0:.0f}s)", flush=True)
        if a_t["x_cm"] < best:
            best = a_t["x_cm"]
            torch.save(dict(state=planner.state_dict(), vocab=vocab), "data/planner.pt")
    print("saved data/planner.pt (best teacher-forced val articulator error)")


if __name__ == "__main__":
    main()
