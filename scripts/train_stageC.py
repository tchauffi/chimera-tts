"""Stage C: teach the TTS planner real speech's trajectories (articulation, breath, pitch contour, timing).

usage: python scripts/train_stageC.py [steps] [tag] [weights, e.g. art=0,anchor=1,anchor_dur=0.5]
Data: data/stageC.pt (scripts/prep_stageC.py): 8-word crops of 103 speakers' recordings (French and English) with the voice
autoencoder's realized articulators / abduction / breath gate, the speaker-normalised pitch (pYIN, voiced frames, scaled to
a 110 Hz median) and the real word timings. The planner (from data/planner_stageB_v5.pt, plus a zero-initialised input
for the speaker's body: planner.load_planner(n_voice=6)) decodes with its segment durations forced to the real word
timings; its tracks go through ArticDynamics and SourceDynamics (renderer.py) and are compared frame by frame:
  art    realized articulators, L1 normalised by each articulator's range
  f0     log pitch on voiced frames
  gate   breath gate; abd: abduction
  dur    log word durations against the real ones
  anchor L1 to the frozen v5 planner's effective targets (keeps what stage B learned about intelligibility)
  anchor_dur  L1 between the planner's log segment durations and v5's (keeps v5's speaking rate)
  anchor_src  L1 between the planner's realised source (breath gate, abduction, log f0) and v5's
With art=0 and a strong anchor, only the prosody (pitch contour, breath, abduction, timing) is learned from real speech.
Env PHONES=1: data/stageC_phones.pt (scripts/align_phones.py): segment durations forced to the real phone timing (exact
timeline), so the articulation targets line up phone by phone; the duration loss is per segment.
Env STYLE (comma-separated data/style_<set>.npz, scripts/style_codes.py): the planner also takes the voice-style latent z
of the VAE voice encoder, from *another* recording of the crop's speaker (a sample of its posterior while training, the
mean at validation), and gets a per-frame log-scale head; loss nll: the Laplace negative log-likelihood of the voice
encoder's realized state (articulators / range, abduction / 0.4, breath gate, log f0 on voiced frames) under the planner
(the probabilistic form of the L1 terms art, abd, gate, f0; use nll=1 with those at 0).
With per-frame knobs in the data (retarget_stageC.py), an extra head learns them (loss extra: L1 over each range).
No renderer in the loop. Writes data/planner_stageC[_tag].pt (best validation loss), with n_voice in the checkpoint.
"""
import copy
import math
import sys
import time

import numpy as np
import torch

from diff_chimera.geomnet import A_MAX, A_MIN, load_geomnet
from diff_chimera.planner import load_planner
from diff_chimera.renderer import CTRL_HZ, Renderer, SourceDynamics
from diff_chimera.voice_ae import V_HI, V_LO
from train_stageB import forced_durations, frame_times, seg_batch

DEV = "cuda"
BS = 16
W = dict(nll=0.0, art=1.0, f0=1.0, gate=0.5, abd=2.0, dur=0.5, anchor=0.1, anchor_dur=0.0, anchor_src=0.0, extra=1.0)
PHONES = __import__("os").environ.get("PHONES") == "1"


def targets(items, F):
    B = len(items)
    x = torch.zeros(B, F, 17); f0 = torch.full((B, F), 110.0); vm = torch.zeros(B, F); gate = torch.zeros(B, F); abd = torch.zeros(B, F); m = torch.zeros(B, F)
    for b, d in enumerate(items):
        n = min(F, len(d["x"]))
        x[b, :n] = torch.tensor(d["x"][:n]); gate[b, :n] = torch.tensor(d["gate"][:n]); abd[b, :n] = torch.tensor(d["abd"][:n])
        f = d["f0n"][:n]; v = ~np.isnan(f)
        f0[b, :n] = torch.tensor(np.nan_to_num(f, nan=110.0)); vm[b, :n] = torch.tensor(v.astype(np.float32)); m[b, :n] = torch.tensor(d["valid"][:n].astype(np.float32))
    voice = torch.tensor(np.stack([d["voice"] for d in items]))
    ex = None
    if "vq" in items[0]:  # per-frame source knobs of the voice autoencoder (retarget_stageC.py): vq, asp, press
        ex = torch.zeros(B, F, 3)
        for b, d in enumerate(items):
            n = min(F, len(d["x"]))
            ex[b, :n] = torch.tensor(np.stack([d["vq"][:n], d["asp"][:n], d["press"][:n]], -1).astype(np.float32))
        ex = ex.to(DEV)
    return [t.to(DEV) for t in (x, f0, vm, gate, abd, m, voice)] + [ex]


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    if len(sys.argv) > 3:
        for kv in sys.argv[3].split(","):
            k, v = kv.split("="); W[k] = float(v)
    print("loss weights:", W, flush=True)
    src = __import__("os").environ.get("DATA") or ("data/stageC_phones.pt" if PHONES else "data/stageC.pt")
    data = [d for f in src.split(",") for d in torch.load(f, weights_only=False)]   # Env DATA: comma-separated crop files
    if PHONES:
        data = [d for d in data if "durs_ph" in d]
    tr = [d for d in data if d["split"] == "train"]; va = [d for d in data if d["split"] == "val"]
    print(f"{len(tr)} train / {len(va)} val crops", flush=True)
    import os
    style = None
    if os.environ.get("STYLE"):
        style = {}
        for f in os.environ["STYLE"].split(","):
            z = np.load(f)
            for n_, sp_, mu_, lv_ in zip(z["names"], z["speaker"], z["mu"], z["lv"]):
                style[str(n_)] = (str(sp_), mu_, lv_)
        by_spk = {}
        for n_, (sp_, _, _) in style.items():
            by_spk.setdefault(sp_, []).append(n_)
        data = [d for d in data if d["utt"] in style]
        tr = [d for d in data if d["split"] == "train"]; va = [d for d in data if d["split"] == "val"]
        print(f"style codes for {len(style)} recordings; {len(tr)} train / {len(va)} val crops with one", flush=True)
    n_style = 0 if style is None else len(next(iter(style.values()))[1])
    n_extra = 3 if "vq" in data[0] else 0
    planner = load_planner(os.environ.get("INIT", "data/planner_stageB_v5.pt"), DEV, n_voice=6, n_style=n_style, n_scale=20 if style else 0,
                           n_extra=n_extra); planner.train()  # Env INIT

    def style_of(items, train):
        """z of another recording of each crop's speaker: a posterior sample (training) or the mean (validation)"""
        out = []
        for d in items:
            pool = [n_ for n_ in by_spk[style[d["utt"]][0]] if n_ != d["utt"]] or [d["utt"]]
            n_ = pool[int(np.random.randint(len(pool)))] if train else sorted(pool)[0]
            _, mu_, lv_ = style[n_]
            z_ = mu_ + (np.random.randn(*mu_.shape) * np.exp(0.5 * lv_) if train else 0.0)
            out.append(z_.astype(np.float32))
        return torch.tensor(np.stack(out), device=DEV)
    anchor = copy.deepcopy(planner).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    r = Renderer(geomnet=load_geomnet("data/geomnet_body.pt")).to(DEV)
    span = (torch.tensor(A_MAX) - torch.tensor(A_MIN)).to(DEV)
    names = ("abduction", "closure", "breath", "f0")

    def run(items):
        seg, member, pause, real, wmask = seg_batch(items, planner.vocab)
        x_t, f0_t, vm, gate_t, abd_t, m, voice, ex_t = targets(items, int(math.ceil(max(d["audio_end"] - d["audio_start"] for d in items) / 0.01)))
        seg["voice"] = voice
        if style is not None:
            seg["style"] = style_of(items, planner.training)
        h, logd = planner.encode(seg)
        durs, word_pred = forced_durations(logd, member, pause, real)
        if PHONES:  # the real phone timing (exact timeline)
            dph = torch.zeros_like(durs)
            for b, d in enumerate(items):
                dph[b, : len(d["durs_ph"])] = torch.tensor(d["durs_ph"], device=DEV)
            durs = dph
        F = x_t.shape[1]
        t = frame_times(F)[None].expand(len(items), -1)
        v, w = planner.decode(h, seg, durs, t, t_start=0.11)
        steps_ = torch.round(t[0] * CTRL_HZ).long()
        x = r.dyn(v[..., :17], w[..., :17], steps_)
        scale = V_LO["scale"] + (V_HI["scale"] - V_LO["scale"]) * (voice[:, 0] + 1) / 2
        sd = SourceDynamics(0.0022, 7.2, torch.full((len(items), 1), 110.0, device=DEV), (scale ** 2)[:, None])
        src = sd({f"{c}_v": v[..., 17 + i] for i, c in enumerate(names)} | {f"{c}_w": w[..., 17 + i] for i, c in enumerate(names)})
        den = m.sum().clamp_min(1)
        L = dict(art=((((x - x_t) / span).abs().mean(-1)) * m).sum() / den,
                 f0=((torch.log(src["f0"]) - torch.log(f0_t)).abs() * vm * m).sum() / (vm * m).sum().clamp_min(1),
                 gate=((src["gate"] - gate_t).abs() * m).sum() / den,
                 abd=((src["abduction"] - abd_t).abs() * m).sum() / den,
                 dur=((torch.log(word_pred.clamp_min(1e-3)) - torch.log(real)).abs() * wmask).sum() / wmask.sum())
        if planner.last_log_scale is not None:  # Laplace NLL of the realized state under the planner
            ls = planner.last_log_scale.clamp(-7.0, 3.0)
            res = torch.cat([(x - x_t) / span, ((src["abduction"] - abd_t) / 0.4)[..., None], (src["gate"] - gate_t)[..., None],
                             (torch.log(src["f0"]) - torch.log(f0_t))[..., None]], -1)
            wt = torch.cat([m[..., None].expand(-1, -1, 19), (vm * m)[..., None]], -1)
            L["nll"] = (((res.abs() / ls.exp() + ls) * wt).sum(-1)).sum() / wt.sum()
            L["scale"] = (ls.exp() * wt).sum() / wt.sum()
        else:
            L["nll"] = torch.zeros((), device=DEV)
        if ex_t is not None:  # L1 of the knobs, each over its range (vq 1, asp 2, press 0.7)
            e = planner.last_extra
            res_e = ((e["vq"] - ex_t[..., 0]).abs() + (e["asp"] - ex_t[..., 1]).abs() / 2 + (e["press"] - ex_t[..., 2]).abs() / 0.7) / 3
            L["extra"] = (res_e * m).sum() / den
        else:
            L["extra"] = torch.zeros((), device=DEV)
        if PHONES:
            sm_ = seg["mask"].float() * (seg["kind"] != 10).float()          # segments, pauses excluded (KINDS.index("pause") == 10)
            L["dur"] = ((logd - torch.log(durs.clamp_min(1e-3))).abs() * sm_).sum() / sm_.sum()
        with torch.no_grad():
            seg_a = dict(seg); seg_a.pop("voice"); seg_a.pop("style", None)
            ha, logd_a = anchor.encode(seg_a)
            va_, wa_ = anchor.decode(ha, seg_a, durs.detach(), t, t_start=0.11)
        base = r.dyn.neutral.expand_as(v[..., :17])
        L["anchor"] = (r.dyn.target(v[..., :17], w[..., :17], base) - r.dyn.target(va_[..., :17], wa_[..., :17], base)).abs().mean()
        sm = seg["mask"].float() * (torch.tensor([[k != "‖" for k in d["tok"]] + [False] * (seg["mask"].shape[1] - len(d["tok"])) for d in items], device=DEV)).float()
        L["anchor_dur"] = ((logd - logd_a).abs() * sm).sum() / sm.sum().clamp_min(1)
        with torch.no_grad():
            sa = sd({f"{c}_v": va_[..., 17 + i] for i, c in enumerate(names)} | {f"{c}_w": wa_[..., 17 + i] for i, c in enumerate(names)})
        L["anchor_src"] = (((src["gate"] - sa["gate"]).abs() + 2 * (src["abduction"] - sa["abduction"]).abs() + (torch.log(src["f0"]) - torch.log(sa["f0"])).abs()) * m).sum() / den
        return L

    BALANCE = os.environ.get("BALANCE") == "1"   # Env BALANCE=1: French and English batches equally often
    by_lang = {lg: [d for d in tr if d["lang"] == lg] for lg in ("fr", "en")}
    opt = torch.optim.AdamW(planner.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(0); t0 = time.time(); best = float("inf")
    out = f"data/planner_stageC{('_' + tag) if tag else ''}.pt"
    for step in range(steps):
        if BALANCE:  # each batch from one language, French and English equally often
            pool = by_lang["fr" if rng.random() < 0.5 else "en"]
            L = run([pool[i] for i in rng.choice(len(pool), BS, replace=False)])
        else:
            L = run([tr[i] for i in rng.choice(len(tr), BS, replace=False)])
        loss = sum(W[k] * L[k] for k in W)
        if not torch.isfinite(loss):
            print(f"  step {step}: non-finite loss, skipped", flush=True); continue
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0); opt.step(); sched.step()
        if step % 250 == 0:
            print(f"  step {step:5d} " + " ".join(f"{k} {v.item():.4f}" for k, v in L.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
        if (step + 1) % 1000 == 0 or step == steps - 1:
            planner.eval()
            with torch.no_grad():
                vals = [run(va[i:i + BS]) for i in range(0, len(va), BS)]
            planner.train()
            mv = {k: float(np.mean([v[k].item() for v in vals])) for k in W}
            score = sum(W[k] * mv[k] for k in ("nll", "art", "f0", "gate", "abd", "dur", "extra"))
            print("  [val] " + " ".join(f"{k} {v:.4f}" for k, v in mv.items()) + f" | score {score:.4f}", flush=True)
            if score < best:
                best = score
                torch.save(dict(state=planner.state_dict(), vocab=list(planner.vocab), n_voice=6, n_style=planner.n_style, n_scale=planner.n_scale,
                                n_extra=planner.n_extra, step=step, val=mv), out)
                print(f"  saved {out}", flush=True)


if __name__ == "__main__":
    main()
