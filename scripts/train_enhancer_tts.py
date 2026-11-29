"""Fine-tune the enhancer so it can run at full strength on text-to-speech without losing words.

usage: python scripts/train_enhancer_tts.py [steps] [tag] [weights, e.g. asr=2,adv_t=0,keep=0.3]
Starts from data/enhancer.pt. Every step has two batches:
  paired  (physics resynthesis, real recording) crops from data/enh/pairs.npz: log-mel L1 to the real recording, the mel
          critic (hinge) and feature matching, as in train_enhancer.py, so the enhancer keeps what it learned
  TTS     sentences spoken by the planner through the physics (data/enh/tts.npz, no real pair), enhanced at full
          strength and decoded by Vocos (differentiable): Whisper-small teacher-forced NLL of the known text (asr), the
          critic (adv), and L1 to the original enhancer's output (keep: holds on to the realism it already adds)
The critic sees real mels against both kinds of enhanced output. Validation: Whisper NLL of held-out TTS clips at full
strength (and of the original enhancer / the physics alone, for reference) and the paired L1. Writes
data/enhancer_tts[_tag].pt (best held-out Whisper NLL with the paired L1 within 0.02 of the original's).
"""
import copy
import sys
import time

import numpy as np
import torch
import torchaudio

from diff_chimera.enhancer import MelCritic, level, load_enhancer

DEV = "cuda"
W = dict(l1=1.0, adv=0.1, fm=1.0, asr=0.5, adv_t=0.1, keep=0.5)
SEG = 24000 * 12 // 5


def main():
    from vocos import Vocos
    from train_stageB import WhisperLoss
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    if len(sys.argv) > 3:
        for kv in sys.argv[3].split(","):
            k, v = kv.split("="); W[k] = float(v)
    print("loss weights:", W, flush=True)
    P = np.load("data/enh/pairs.npz"); T = np.load("data/enh/tts.npz")
    preal, psyn, poff, pz, pdom, psplit = P["real"], P["synth"], P["off"], P["z"], P["domain"], P["split"]
    pidx = [k for k in range(len(psplit)) if psplit[k] == "train" and poff[k + 1] - poff[k] > SEG]
    pval = [k for k in range(len(psplit)) if psplit[k] == "val" and poff[k + 1] - poff[k] > SEG][:64]
    taud, toff, ttext, tlang, tz = T["audio"], T["off"], T["text"], T["lang"], T["z"]
    n = len(ttext); tval = list(range(0, n, 20)); ttr = [k for k in range(n) if k % 20]
    print(f"{len(pidx)} paired train crops, {len(ttr)} TTS train clips, {len(tval)} TTS val clips", flush=True)
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
    for p in voc.parameters():
        p.requires_grad_(False)
    fe = voc.feature_extractor
    G = load_enhancer("data/enhancer.pt"); G.train()
    G0 = copy.deepcopy(G).eval()
    for p in G0.parameters():
        p.requires_grad_(False)
    D = MelCritic().to(DEV)
    asr = WhisperLoss().to(DEV); to16 = torchaudio.transforms.Resample(24000, 16000).to(DEV)
    opt = torch.optim.AdamW(G.parameters(), lr=5e-5, betas=(0.8, 0.99), weight_decay=1e-4)
    optD = torch.optim.AdamW(D.parameters(), lr=1e-4, betas=(0.8, 0.99))
    rng = np.random.default_rng(0)
    one = torch.tensor([1], device=DEV)

    def paired(keys, rand=True):
        ys, yr, zz, dd = [], [], [], []
        for k in keys:
            a, b = poff[k], poff[k + 1]; s0 = int(rng.integers(a, b - SEG)) if rand else a
            ys.append(psyn[s0:s0 + SEG].astype(np.float32)); yr.append(preal[s0:s0 + SEG].astype(np.float32)); zz.append(pz[k]); dd.append(pdom[k])
        Tn = lambda x: torch.tensor(np.stack(x), device=DEV)
        return fe(level(Tn(ys))), fe(level(Tn(yr))), Tn(zz).float(), torch.tensor(dd, device=DEV)

    def tts_batch(keys):
        L = max(toff[k + 1] - toff[k] for k in keys)
        y = np.zeros((len(keys), L), np.float32)
        for i, k in enumerate(keys):
            a = taud[toff[k]:toff[k + 1]].astype(np.float32); y[i, : len(a)] = a
        y = torch.tensor(y, device=DEV)
        return fe(level(y)), torch.tensor(tz[keys], device=DEV).float(), [str(ttext[k]) for k in keys], str(tlang[keys[0]]), y.shape[1]

    def whisper(mel, texts, lang, n):
        asr.tok.set_prefix_tokens(language="french" if lang == "fr" else "english", task="transcribe", predict_timestamps=False)
        y = voc.decode(mel)[:, :n]
        y16 = to16(y)
        return asr(y16 / (y16.abs().amax(1, keepdim=True) + 1e-6) * 0.5, texts)

    @torch.no_grad()
    def validate():
        G.eval(); r = {"enh": [], "orig": [], "phys": []}
        for lang in ("fr", "en"):
            ks = [k for k in tval if tlang[k] == lang]
            for i in range(0, len(ks), 8):
                mt, z, texts, lg, n_ = tts_batch(ks[i:i + 8])
                dom = one.expand(len(texts))
                r["enh"].append(whisper(G(mt, z, dom), texts, lg, n_).item()); r["orig"].append(whisper(G0(mt, z, dom), texts, lg, n_).item())
                r["phys"].append(whisper(mt, texts, lg, n_).item())
        l1 = []
        for i in range(0, len(pval), 16):
            ms, mr, z, d = paired(pval[i:i + 16], rand=False); l1.append((G(ms, z, d) - mr).abs().mean().item())
        G.train()
        return {k: float(np.mean(v)) for k, v in r.items()}, float(np.mean(l1))

    v0, l10 = validate()
    print(f"  [start] TTS Whisper NLL at full strength {v0['enh']:.3f} (original enhancer {v0['orig']:.3f}, physics only {v0['phys']:.3f}) | paired L1 {l10:.3f}", flush=True)
    best = v0["enh"]; out = f"data/enhancer_tts{('_' + tag) if tag else ''}.pt"; t0 = time.time()
    for step in range(steps):
        ms, mr, z, d = paired(rng.choice(pidx, 8, replace=False))
        lang = "fr" if rng.random() < 0.7 else "en"
        pool = [k for k in ttr if tlang[k] == lang]
        mt, zt, texts, lg, n_ = tts_batch(list(rng.choice(pool, 4, replace=False)))
        me = G(ms, z, d); mte = G(mt, zt, one.expand(len(texts)))
        with torch.no_grad():
            m0 = G0(mt, zt, one.expand(len(texts)))
        lr_, fr = D(mr)
        ld = torch.relu(1 - lr_).mean() + 0.5 * (torch.relu(1 + D(me.detach())[0]).mean() + torch.relu(1 + D(mte.detach())[0]).mean())
        optD.zero_grad(); ld.backward(); optD.step()
        lf, ff = D(me); lt, _ = D(mte)
        L = dict(l1=(me - mr).abs().mean(), adv=-lf.mean(), fm=sum((a.detach() - b).abs().mean() for a, b in zip(fr, ff)) / len(ff),
                 asr=whisper(mte, texts, lg, n_), adv_t=-lt.mean(), keep=(mte - m0).abs().mean())
        loss = sum(W[k] * L[k] for k in W)
        if not torch.isfinite(loss):
            print(f"  step {step}: non-finite, skipped", flush=True); continue
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); opt.step()
        if step % 100 == 0:
            print(f"  step {step:5d} " + " ".join(f"{k} {v.item():.3f}" for k, v in L.items()) + f" | D {ld.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        if (step + 1) % 500 == 0 or step == steps - 1:
            v, l1 = validate()
            print(f"  [val] TTS Whisper NLL {v['enh']:.3f} (original {v['orig']:.3f}, physics {v['phys']:.3f}) | paired L1 {l1:.3f} (original {l10:.3f})", flush=True)
            if v["enh"] < best and l1 < l10 + 0.02:
                best = v["enh"]
                torch.save(dict(state=G.state_dict(), config={}, step=step, val=v, paired_l1=l1), out)
                print(f"  saved {out}", flush=True)


if __name__ == "__main__":
    main()
