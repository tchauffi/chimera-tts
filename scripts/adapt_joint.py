"""Joint speaker adaptation through the differentiable simulation: planner, body, voice latent and enhancer at once.

usage: python scripts/adapt_joint.py eval [steps]       the 10 unseen speakers of data/stageC_unseen_phones.pt
Per speaker, its phone-aligned crops (scripts/prep_stageC.py with UNSEEN=1, then align_phones.py) are split: all but 3
for adaptation, 3 held out (the judge's real voice and a same-text fidelity check). Three conditions:
  general  no adaptation (the voice autoencoder's body and z, the UI stack)
  enh      only the enhancer and z are fine-tuned (as adapt_speaker.py, but on the TTS path)
  joint    planner + body (6 parameters, through voice_norm) + z + enhancer, one loss through the simulation
The forward pass is the TTS one with the crop's real phone timing: planner (stage C v2, body input) -> physics (GeomNet
v2, body-scaled airway, breathy source) -> Vocos mel -> enhancer, so the output sits on the recording's clock.
Losses: enh   log-mel L1 of the enhanced mel vs the real crop (Vocos space; real corpus domain, inference uses clean)
        phys  RMS-normalised log-mel L1 of the physics output vs the real crop (stage B's loss; reaches body, planner)
        f0    the planner's realised log f0 vs the crop's pYIN (stage C's), on the speaker's pitch scale
        art   stage C's articulator loss (the autoencoder's trajectories of the crop), weight 0.5
        anchor  planner targets vs the general planner (0.1) and its breath gate / abduction (they hurt intelligibility)
        gen   enhancer L1 on general TTS-domain pairs (one batch per step, keeps it general)
Scores: x-vector (WavLM-SV) similarity of a new sentence to the held-out real audio, ID among the 10 speakers, margin;
same-text log-mel distance on the held-out crops; WER of the new sentences (Whisper base).
Env LR_PLANNER (1e-4), N_SPK (first N speakers), AE (default data/voice_ae_real_z64all.pt), ENHANCER (data/enhancer_z64all.pt), TTS_PAIRS (data/enh/tts_pairs_z64all.npz).
"""
import copy
import os
import sys

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import torch

DEV = "cuda"
AE = os.environ.get("AE", "data/voice_ae_real_z64all.pt")
ENH = os.environ.get("ENHANCER", "data/enhancer_z64all.pt")
TTS_PAIRS = os.environ.get("TTS_PAIRS", "data/enh/tts_pairs_z64all.npz")
PLANNER = "data/planner_stageC_phones.pt"
W = dict(enh=1.0, phys=0.5, f0=1.0, art=0.5, anchor=0.1, anchor_src=0.5, gen=0.5)
SENT = {"fr": ["Bonjour, je suis une voix synthétique, et je parle avec ce corps.", "Le petit chat dort au soleil près de la fenêtre."],
        "en": ["Hello, I am a synthetic voice, speaking with this body.", "The little cat is sleeping in the sun by the window."]}
NAMES = ("abduction", "closure", "breath", "f0")


class Stack:
    def __init__(self):
        from vocos import Vocos
        from diff_chimera.enhancer import load_enhancer
        from diff_chimera.geomnet import A_MAX, A_MIN, load_geomnet
        from diff_chimera.planner import load_planner
        from diff_chimera.renderer import Pipeline, Renderer, load_calibration
        from imitate import Imitator
        self.r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_breathy.pt").to(DEV)
        for p in self.r.parameters():
            p.requires_grad_(False)
        self.pipe = Pipeline(self.r)
        self.P0 = load_planner(PLANNER, DEV).eval()
        for p in self.P0.parameters():
            p.requires_grad_(False)
        self.G0 = load_enhancer(ENH)
        self.voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
        for p in self.voc.parameters():
            p.requires_grad_(False)
        self.im = Imitator(AE); self.im.r = self.r
        self.span = (torch.tensor(A_MAX) - torch.tensor(A_MIN)).to(DEV)
        M = np.load("data/s2s/ssl_multi.npz")
        self.where = {str(n): k for k, n in enumerate(M["names"])}; self.audio, self.ao = M["audio"], M["audio_off"]
        T = np.load(TTS_PAIRS)
        self.T = dict(real=T["real"], synth=T["synth"], off=T["off"], z=T["z"], split=T["split"])
        self.Tk = [k for k in range(len(self.T["split"])) if self.T["split"][k] == "train" and self.T["off"][k + 1] - self.T["off"][k] > 57600]
        import torchaudio
        self.ms = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=240, n_mels=80, f_min=40, f_max=12000, power=1.0).to(DEV)
        self.plans = {}

    def real(self, d):
        k = self.where[d["utt"]]; a = self.audio[self.ao[k]:self.ao[k + 1]]
        n = int(np.ceil((d["audio_end"] - d["audio_start"]) / 0.01)) * 240
        s0 = int(round(d["audio_start"] * 24000)); r = np.zeros(n, np.float32)
        src = a[max(0, s0): s0 + n].astype(np.float32); r[max(0, -s0): max(0, -s0) + len(src)] = src[: n - max(0, -s0)]
        return r

    def mel(self, y):
        from diff_chimera.enhancer import level
        return self.voc.feature_extractor(level(y))

    def mel_pair(self, y, ref):
        rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt() + 1e-9
        Mg, Mr = self.ms(y / rms(y)), self.ms(ref / rms(ref))
        floor = Mr.amax(dim=(1, 2), keepdim=True) * 10 ** (-50 / 20)
        return (torch.log(Mg + floor) - torch.log(Mr + floor)).abs().mean()


def body_of(vn):
    from diff_chimera.voice_ae import V_HI, V_LO, VOICE_KEYS
    return {k: V_LO[k] + (V_HI[k] - V_LO[k]) * (vn[:, j] + 1) / 2 for j, k in enumerate(VOICE_KEYS)}


def run_crops(S, P, G, vn, z, f0m, items, train=True):
    """TTS forward on the crops' real phone timing -> dict of losses, enhanced mel, physics audio."""
    from diff_chimera.renderer import SourceDynamics
    from diff_chimera.voice_ae import V_HI, V_LO
    from train_stageB import frame_times, seg_batch
    from train_stageC import targets
    B = len(items)
    seg, *_ = seg_batch(items, P.vocab)
    F = int(np.ceil(max(d["audio_end"] - d["audio_start"] for d in items) / 0.01))
    x_t, f0_t, vm, gate_t, abd_t, m, _ = targets(items, F)
    vnb = vn.expand(B, -1); body = body_of(vnb)
    seg["voice"] = vnb
    h, _ = P.encode(seg)
    durs = torch.zeros(B, seg["tok"].shape[1], device=DEV)
    for b, d in enumerate(items):
        durs[b, : len(d["durs_ph"])] = torch.tensor(d["durs_ph"], device=DEV)
    t = frame_times(F)
    v, w = P.decode(h, seg, durs, t[None].expand(B, -1), t_start=0.11)
    v = torch.cat([v[..., :20], v[..., 20:21] * (f0m / 110.0), v[..., 21:]], -1)
    f0b = torch.full((B,), f0m, device=DEV)
    if train:
        y, x, src = torch.utils.checkpoint.checkpoint(lambda a, b_: S.pipe(a, b_, t, f0b, body), v, w, use_reentrant=False)
    else:
        y, x, src = S.pipe(v, w, t, f0b, body)
    reals = [S.real(d) for d in items]
    n = min(y.shape[1], min(len(r_) for r_ in reals))       # the shortest crop: no padding inside the audio losses
    real = torch.tensor(np.stack([r_[:n] for r_ in reals]), device=DEV); y = y[:, :n]
    dom = torch.tensor([0 if d["utt"].startswith("mls") else 1 for d in items], device=DEV)
    ms_, mr = S.mel(y), S.mel(real)
    me = G(ms_, z.expand(B, -1), dom)
    L = dict(enh=(me - mr).abs().mean(), phys=S.mel_pair(y, real))
    den = m.sum().clamp_min(1)
    L["f0"] = ((torch.log(src["f0"][:, :F]) - torch.log(f0_t * f0m / 110.0)).abs() * vm * m).sum() / (vm * m).sum().clamp_min(1)
    L["art"] = ((((x[:, :F] - x_t) / S.span).abs().mean(-1)) * m).sum() / den
    if train:
        with torch.no_grad():
            seg0 = dict(seg); seg0["voice"] = seg0["voice"].detach()
            h0, _ = S.P0.encode(seg0)
            v0, w0 = S.P0.decode(h0, seg0, durs, t[None].expand(B, -1), t_start=0.11)
            sd = SourceDynamics(0.0022, 7.2, torch.full((B, 1), 110.0, device=DEV), (body["scale"].detach() ** 2)[:, None])
            sa = sd({f"{c}_v": v0[..., 17 + i] for i, c in enumerate(NAMES)} | {f"{c}_w": w0[..., 17 + i] for i, c in enumerate(NAMES)})
        base = S.r.dyn.neutral.expand_as(v[..., :17])
        L["anchor"] = (S.r.dyn.target(v[..., :17], w[..., :17], base) - S.r.dyn.target(v0[..., :17], w0[..., :17], base)).abs().mean()
        L["anchor_src"] = (((src["gate"] - sa["gate"]).abs() + 2 * (src["abduction"] - sa["abduction"]).abs()) * m).sum() / den
    return L, me, y, real


def gen_loss(S, G, rng, bs=4):
    ys, yr, zz = [], [], []
    for _ in range(bs):
        k = S.Tk[int(rng.integers(len(S.Tk)))]; a0, b0 = S.T["off"][k], S.T["off"][k + 1]
        a = int(rng.integers(a0, b0 - 57600)); ys.append(S.T["synth"][a:a + 57600].astype(np.float32)); yr.append(S.T["real"][a:a + 57600].astype(np.float32)); zz.append(S.T["z"][k])
    T = lambda x: torch.tensor(np.stack(x), device=DEV)
    with torch.no_grad():
        ms_, mr = S.mel(T(ys)), S.mel(T(yr))
    return (G(ms_, T(zz).float(), torch.ones(bs, dtype=torch.long, device=DEV)) - mr).abs().mean()


def adapt(S, crops, vn0, z0, f0m, mode, steps, bs=4, seed=0):
    P = copy.deepcopy(S.P0); G = copy.deepcopy(S.G0)
    vn = vn0.clone().requires_grad_(mode == "joint"); z = z0.clone().requires_grad_(True)
    groups = [dict(params=list(G.parameters()), lr=5e-5), dict(params=[z], lr=1e-2)]
    if mode == "joint":
        for p_ in P.parameters():                  # the copy of the frozen general planner: unfreeze it
            p_.requires_grad_(True)
        groups += [dict(params=list(P.parameters()), lr=float(os.environ.get("LR_PLANNER", "1e-4"))), dict(params=[vn], lr=1e-2)]
        P.train()
    else:
        P.eval()
        for p in P.parameters():
            p.requires_grad_(False)
    G.train()
    opt = torch.optim.AdamW(groups, betas=(0.8, 0.99), weight_decay=1e-4)
    rng = np.random.default_rng(seed); hist = []
    for step in range(steps):
        items = [crops[int(i)] for i in rng.choice(len(crops), min(bs, len(crops)), replace=False)]
        while len(items) > 1 and len(items) * max(d["audio_end"] - d["audio_start"] for d in items) > 12.0:
            items = items[:-1]                      # at most 12 s of padded audio per batch (GPU memory)
        L, *_ = run_crops(S, P, G, vn.clamp(-1, 1), z, f0m, items)
        L["gen"] = gen_loss(S, G, rng)
        keys = W if mode == "joint" else ("enh", "gen")
        loss = sum(W[k] * L[k] for k in keys if k in L)
        if not torch.isfinite(loss):
            continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(G.parameters()) + list(P.parameters()) + [z, vn], 1.0)
        opt.step()
        with torch.no_grad():
            vn.clamp_(-1, 1)
        hist.append({k: float(v) for k, v in L.items()})
    P.eval(); G.eval()
    return P, G, vn.detach().clamp(-1, 1), z.detach(), hist


@torch.no_grad()
def speak(S, P, G, vn, z, f0m, text, lang):
    from diff_chimera.enhancer import level
    from eval_tts import frame_times, plan
    from make_examples import seg_inputs
    from tts_baseline import to_ipa
    if (text, lang) not in S.plans:
        S.plans[(text, lang)] = plan([{"name": "a", "ipa": to_ipa(text, lang), "params": {}}])["a"]["segments"]
    seg = seg_inputs(S.plans[(text, lang)], P.vocab, lang); seg["voice"] = vn
    h, logd = P.encode(seg); d = torch.exp(logd)
    F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
    v, w = P.decode(h, seg, d, t[None], t_start=0.11); v = v.clone(); v[..., 20] *= f0m / 110.0
    torch.manual_seed(0); y = S.pipe(v, w, t, torch.tensor([f0m], device=DEV), body_of(vn))[0][0]
    m = S.voc.feature_extractor(level(y[None])); me = G(m, z, torch.tensor([1], device=DEV))
    return S.voc.decode(me)[0, : y.shape[0]].cpu().numpy()


def evaluate(steps):
    import soundfile as sf
    from faster_whisper import WhisperModel
    from imitate import SpeakerSim, norm
    from scipy.signal import resample_poly
    from tts_baseline import wer
    from diff_chimera.voice_ae import voice_norm
    data = [d for d in torch.load("data/stageC_unseen_phones.pt", weights_only=False) if "durs_ph" in d]
    S = Stack()
    by = {}
    for d in data:
        by.setdefault(d["speaker"], []).append(d)
    spks = sorted(s for s in by if len(by[s]) >= 8)[: int(os.environ.get("N_SPK", "99"))]
    print(f"{len(spks)} speakers: " + ", ".join(f"{s} ({len(by[s])} crops)" for s in spks), flush=True)
    out = "data/examples/adapt_joint"; os.makedirs(out, exist_ok=True)
    res, judge, fid = {}, {}, {}
    for s in spks:
        crops = by[s]; held, ad = crops[-3:], crops[:-3]
        lang = crops[0]["lang"]; f0m = float(np.median([d["f0_median"] for d in crops]))
        refs = [S.real(d) for d in ad[:12]]
        with torch.no_grad():
            z0, body0, _, _ = S.im.voice(np.concatenate(refs[:4]), 0, refs[4:])
        vn0 = voice_norm(body0).float()
        judge[s] = np.concatenate([S.real(d) for d in held])
        for mode in ("general", "enh", "joint"):
            if mode == "general":
                P, G, vn, z, hist = S.P0, S.G0, vn0, z0, []
            else:
                P, G, vn, z, hist = adapt(S, ad, vn0, z0, f0m, mode, steps)
            res[(mode, s)] = [speak(S, P, G, vn, z, f0m, t_, lang) for t_ in SENT[lang]]
            with torch.no_grad():
                fid[(mode, s)] = float(np.mean([run_crops(S, P, G, vn, z, f0m, [d], train=False)[0]["enh"].item() for d in held]))
            msg = f"  {s} {mode:7s} held-out same-text mel L1 {fid[(mode, s)]:.3f}"
            if hist:
                h0, h1 = hist[:20], hist[-20:]
                msg += " | " + " ".join(f"{k} {np.mean([x[k] for x in h0 if k in x]):.3f}->{np.mean([x[k] for x in h1 if k in x]):.3f}" for k in h1[0])
                msg += f" | body {np.round(vn.cpu().numpy()[0] - vn0.cpu().numpy()[0], 2).tolist()}"
            print(msg, flush=True)
            if mode != "general":
                del P, G
            torch.cuda.empty_cache()
    ss = SpeakerSim(); asr = WhisperModel("base", device="cpu", compute_type="int8")
    H = torch.stack([ss.emb(judge[s]) for s in spks])
    for mode in ("general", "enh", "joint"):
        sims = []
        for k_ in range(2):
            E = torch.stack([ss.emb(res[(mode, s)][k_]) for s in spks]); sims.append((E @ H.T).cpu().numpy())
        Sm = np.mean(sims, 0); own = np.diag(Sm); other = (Sm.sum(1) - own) / (len(spks) - 1)
        ids = np.mean([np.mean(x.argmax(1) == np.arange(len(spks))) for x in sims])
        e = k = 0
        for s in spks:
            lang = by[s][0]["lang"]
            for y, tx in zip(res[(mode, s)], SENT[lang]):
                hyp = " ".join(x.text for x in asr.transcribe(resample_poly(norm(y), 2, 3).astype(np.float32), language=lang, beam_size=1)[0])
                ee, kk = wer(tx, hyp); e += ee; k += kk
        print(f"{mode:7s}: similarity to target {own.mean():.3f}, to others {other.mean():.3f}, margin {(own - other).mean():+.3f}, "
              f"ID among {len(spks)} {ids * 100:.0f}% | held-out same-text mel L1 {np.mean([fid[(mode, s)] for s in spks]):.3f} | WER {100 * e / k:.1f}%", flush=True)
    for s in spks:
        sf.write(f"{out}/real_{s}.wav", norm(judge[s]), 24000)
        for mode in ("general", "enh", "joint"):
            sf.write(f"{out}/{mode}_{s}.wav", norm(res[(mode, s)][0]), 24000)


if __name__ == "__main__":
    evaluate(int(sys.argv[2]) if len(sys.argv) > 2 else 300)
