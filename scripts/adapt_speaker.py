"""Speaker adaptation: fine-tune the enhancer for one target voice on that speaker's own recordings.

usage: python scripts/adapt_speaker.py eval [steps]     held-out test: the 22 unseen speakers of train_voice_ae_real.py
                                                        (SETS multi,more), general vs adapted, judged on another clip
       python scripts/adapt_speaker.py <ref.wav> [...] --out data/adapt/<name>.pt [--steps N]
Env AE (voice autoencoder, default data/voice_ae_real_z64all.pt), ENHANCER (default data/enhancer_z64all.pt),
TTS_PAIRS (general TTS-domain pairs mixed into every batch so the enhancer keeps the planner's domain, default
data/enh/tts_pairs_z64all.npz).
Pairs for the target: each reference recording -> voice autoencoder (its z averaged over all references) -> state, with
the measured pitch on voiced frames -> physics resynthesis, aligned with the recording (same frames); the enhancer copy
is trained on 2.4 s crops of them (log-mel L1 in Vocos space), half of each batch from the general TTS-domain pairs.
The adapted enhancer keeps the target's z; at inference it replaces the general one for that voice.
"""
import copy
import os
import sys

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import torch

DEV = "cuda"
SEG = 24000 * 12 // 5
AE = os.environ.get("AE", "data/voice_ae_real_z64all.pt")
ENH = os.environ.get("ENHANCER", "data/enhancer_z64all.pt")
TTS_PAIRS = os.environ.get("TTS_PAIRS", "data/enh/tts_pairs_z64all.npz")


class Adapter:
    def __init__(self, im, G, fe):
        from diff_chimera.renderer import Renderer, load_calibration
        from diff_chimera.geomnet import load_geomnet
        self.im, self.G0, self.fe = im, G, fe
        self.r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_breathy.pt").to(DEV)
        P = np.load(TTS_PAIRS)
        self.P = dict(real=P["real"], synth=P["synth"], off=P["off"], z=P["z"], split=P["split"])
        self.Pk = [k for k in range(len(self.P["split"])) if self.P["split"][k] == "train" and self.P["off"][k + 1] - self.P["off"][k] > SEG]

    @torch.no_grad()
    def pairs(self, refs):
        """refs: 24 kHz recordings of the target -> (list of (synth, real) arrays, z [1, z_dim], body, f0 median)."""
        from diff_chimera.s2s import state_to_src
        z, body, f0m, _ = self.im.voice(refs[0], 0, refs[1:])
        out = []
        for k, y in enumerate(refs):
            for a in range(0, len(y), 10 * 24000):          # 10 s pieces
                piece = y[a:a + 10 * 24000]
                if len(piece) < SEG + 2400:
                    continue
                aud, mel, ssl, n = self.im.features(piece)
                f0, _ = self.im.pitch(piece, n)
                st, _, b = self.im.ae(mel, ssl, z=z)
                st = dict(st); f0t = torch.tensor(np.nan_to_num(f0, nan=0.0), device=DEV, dtype=torch.float32)[None]
                st["f0"] = torch.where(f0t > 0, f0t, st["f0"])
                torch.manual_seed(k)
                ys = self.r.render(self.r.geometry(st["x"], b), state_to_src(st))[0][: aud.shape[1]]
                if torch.isfinite(ys).all():
                    out.append((ys.cpu().numpy().astype(np.float32), aud[0, : ys.shape[0]].cpu().numpy().astype(np.float32)))
        return out, z, body, f0m

    def adapt(self, pairs, z, steps=300, lr=5e-5, bs=8, seed=0):
        from diff_chimera.enhancer import level
        G = copy.deepcopy(self.G0).train()
        opt = torch.optim.AdamW(G.parameters(), lr=lr, betas=(0.8, 0.99), weight_decay=1e-4)
        rng = np.random.default_rng(seed); P = self.P
        mel = lambda y: self.fe(level(y))
        for _ in range(steps):
            ys, yr, zz = [], [], []
            for b in range(bs):
                if b < bs // 2:      # the target's own pairs
                    s, r = pairs[int(rng.integers(len(pairs)))]; a = int(rng.integers(0, len(s) - SEG + 1))
                    ys.append(s[a:a + SEG]); yr.append(r[a:a + SEG]); zz.append(z[0].cpu().numpy())
                else:                # general TTS-domain pairs (keep the planner's domain)
                    k = self.Pk[int(rng.integers(len(self.Pk)))]; a0, b0 = P["off"][k], P["off"][k + 1]
                    a = int(rng.integers(a0, b0 - SEG)); ys.append(P["synth"][a:a + SEG].astype(np.float32)); yr.append(P["real"][a:a + SEG].astype(np.float32)); zz.append(P["z"][k])
            T = lambda x: torch.tensor(np.stack(x), device=DEV)
            with torch.no_grad():
                ms, mr = mel(T(ys)), mel(T(yr))
            loss = (G(ms, T(zz).float(), torch.ones(bs, dtype=torch.long, device=DEV)) - mr).abs().mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); opt.step()
        return G.eval()


def setup():
    from vocos import Vocos
    from diff_chimera.enhancer import load_enhancer
    from imitate import Imitator
    im = Imitator(AE)
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
    return Adapter(im, load_enhancer(ENH), voc.feature_extractor), voc


def tts(ad, voc, G, text, lang, body, f0, z, strength=1.0):
    """The UI's path: stage C planner (body-aware) -> physics -> enhancer G -> Vocos."""
    from diff_chimera.enhancer import level
    from diff_chimera.planner import load_planner
    from diff_chimera.renderer import Pipeline
    from diff_chimera.voice_ae import voice_norm
    from eval_tts import frame_times, plan
    from make_examples import seg_inputs
    from tts_baseline import to_ipa
    if not hasattr(ad, "planner"):
        ad.planner = load_planner("data/planner_stageC_phones.pt", DEV).eval(); ad.plans = {}
    key = (text, lang)
    if key not in ad.plans:
        ad.plans[key] = plan([{"name": "a", "ipa": to_ipa(text, lang), "params": {}}])["a"]["segments"]
    with torch.no_grad():
        seg = seg_inputs(ad.plans[key], ad.planner.vocab, lang); seg["voice"] = voice_norm(body)
        h, logd = ad.planner.encode(seg); d = torch.exp(logd)
        F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
        v, w = ad.planner.decode(h, seg, d, t[None], t_start=0.11); v = v.clone(); v[..., 20] *= f0 / 110.0
        torch.manual_seed(0); y = Pipeline(ad.r)(v, w, t, torch.tensor([f0], device=DEV), body)[0][0]
        m = voc.feature_extractor(level(y[None])); me = G(m, z.reshape(1, -1).float(), torch.tensor([1], device=DEV))
        return voc.decode(m + strength * (me - m))[0, : y.shape[0]].cpu().numpy()


SENT = {"fr": "Bonjour, je suis une voix synthétique, et je parle avec ce corps.", "en": "Hello, I am a synthetic voice, speaking with this body."}


def evaluate(steps):
    import soundfile as sf
    from imitate import SpeakerSim, norm
    import gc
    from train_voice_ae_real import _load_set
    uns = {}
    for set_name in ("multi", "more"):      # keep only the unseen speakers of each set (low memory)
        for it in _load_set(set_name):
            if it["split"] == "unseen":
                uns.setdefault(it["speaker"], []).append(it)
        gc.collect()
    ad, voc = setup()
    spks = sorted(s_ for s_ in uns if len(uns[s_]) >= 3)   # at least 2 reference clips + the judge's
    print(f"{len(spks)} unseen speakers with 3+ clips", flush=True); out = "data/examples/adapt"; os.makedirs(out, exist_ok=True)
    res = {}
    for s in spks:
        refs = [x["audio"].astype(np.float32) for x in uns[s][:-1]][:12]       # all but the judge's clip, at most 12
        pr, z, body, f0 = ad.pairs(refs)
        lang = uns[s][0]["lang"]
        res[("gen", s)] = tts(ad, voc, ad.G0, SENT[lang], lang, body, f0, z)
        G = ad.adapt(pr, z, steps)
        res[("ada", s)] = tts(ad, voc, G, SENT[lang], lang, body, f0, z)
        print(f"  {s}: {len(pr)} pairs, {sum(len(p[0]) for p in pr) / 24000:.0f} s of reference", flush=True)
        del G; torch.cuda.empty_cache()
    ss = SpeakerSim()
    H = torch.stack([ss.emb(uns[s][-1]["audio"][: 8 * 24000].astype(np.float32)) for s in spks])
    for tag in ("gen", "ada"):
        E = torch.stack([ss.emb(res[(tag, s)]) for s in spks]); S = (E @ H.T).cpu().numpy()
        own = np.diag(S); other = (S.sum(1) - own) / (len(spks) - 1)
        print(f"{tag}: similarity to target {own.mean():.3f}, to others {other.mean():.3f}, margin {(own - other).mean():+.3f}, "
              f"ID among {len(spks)} {np.mean(S.argmax(1) == np.arange(len(spks))) * 100:.0f}%", flush=True)
    for s in spks[::4]:
        for tag in ("gen", "ada"):
            sf.write(f"{out}/{tag}_{s}.wav", norm(res[(tag, s)]), 24000)
        sf.write(f"{out}/ref_{s}.wav", norm(uns[s][-1]["audio"][: 8 * 24000].astype(np.float32)), 24000)


def main():
    if sys.argv[1] == "eval":
        evaluate(int(sys.argv[2]) if len(sys.argv) > 2 else 300)
        return
    from imitate import load24
    a = sys.argv[1:]
    out = a[a.index("--out") + 1]; steps = int(a[a.index("--steps") + 1]) if "--steps" in a else 300
    refs = [load24(p) for p in a if p.endswith((".wav", ".flac")) and p != out]
    ad, _ = setup()
    pr, z, body, f0 = ad.pairs(refs)
    G = ad.adapt(pr, z, steps)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save(dict(state=G.state_dict(), config=dict(z_dim=int(z.shape[1])), z=z.cpu(), body={k: v.cpu() for k, v in body.items()}, f0=f0), out)
    print(f"adapted on {len(pr)} pieces ({sum(len(p[0]) for p in pr) / 24000:.0f} s) -> {out}")


if __name__ == "__main__":
    main()
