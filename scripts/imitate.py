"""Imitate a voice through the physics: reference recording -> voice latent z -> body -> TTS of any text with that body.

usage: python scripts/imitate.py <reference.wav|.flac> "<text>" <fr|en> <out.wav> [--refine N] [--ae data/voice_ae_real_v1.pt]
       python scripts/imitate.py demo                 (unseen corpus speakers + voices sampled from the prior ->
                                                        data/examples/imitate.html)
Steps: the reference's WavLM + mel features -> SpeakerEncoder -> z -> VoiceMap -> the 6 body parameters; its pitch
(pYIN median) sets the TTS pitch (the planner's f0 track, made around 110 Hz, is scaled to it); optional refinement:
N Adam steps on z against the reference's own resynthesis (mel + WavLM); then the stage-B planner's tracks for the text
go through the body-conditioned pipeline (GeomNet v2, scaled airway, body source, renderer v7).
"""
import html
import os
import sys

os.environ.setdefault("EVAL_OUT", "data/examples")

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly

from diff_chimera.geomnet import load_geomnet
from diff_chimera.planner import Planner
from diff_chimera.renderer import Pipeline, Renderer, load_calibration
from diff_chimera.s2s import MelFeatures, SSLFeatures, ssl_to_frames
from diff_chimera.voice_ae import VOICE_KEYS, load_voice_ae, pitch_stats, resynthesize

DEV = "cuda"
PLANNER = "data/planner_stageB_v5.pt"
CALIB = "data/renderer_calib_v7.pt"


class Imitator:
    def __init__(self, ae_path="data/voice_ae_real_v1.pt"):
        self.ae = load_voice_ae(ae_path)
        self.r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), CALIB).to(DEV)
        for p in self.r.parameters():
            p.requires_grad_(False)
        self.pipe = Pipeline(self.r)
        c = torch.load(PLANNER, weights_only=False)
        self.planner = Planner(c["vocab"]).to(DEV); self.planner.load_state_dict(c["state"]); self.planner.eval()
        self.feats = MelFeatures().to(DEV); self.ssl = SSLFeatures()

    def features(self, y24):
        n = len(y24) // 240; y24 = y24[: n * 240]
        h = torch.tensor(self.ssl(resample_poly(y24, 2, 3).astype(np.float32)).astype(np.float32), device=DEV)[None]
        aud = torch.tensor(y24, device=DEV)[None]
        return aud, self.feats(aud, n), ssl_to_frames(h, n), n

    def pitch(self, y24, n):
        f0, _, _ = librosa.pyin(resample_poly(y24, 2, 3).astype(np.float64), fmin=60, fmax=450, sr=16000, frame_length=1024, hop_length=160)
        f0 = f0[1:n + 1]
        f0t = torch.tensor(np.nan_to_num(f0, nan=100.0), device=DEV, dtype=torch.float32)[None]
        vt = torch.tensor(np.isfinite(f0), device=DEV)[None]
        return f0, pitch_stats(f0t, vt)

    def voice(self, y24, refine=0, more=()):
        """y24: the reference (24 kHz); more: other recordings of the same speaker (their z are averaged in).
        -> z [1, 16], body dict, median f0 (Hz), and the reference's resynthesis (audio)."""
        aud, mel, ssl, n = self.features(y24)
        f0, ps = self.pitch(y24, n)
        f0s = [f0[np.isfinite(f0)]]
        with torch.no_grad():
            zs = [self.ae.spk(mel, ssl, None, ps if self.ae.n_pitch else None)]
            for y in more:
                a2, m2, s2, n2 = self.features(y)
                f2, p2 = self.pitch(y, n2); f0s.append(f2[np.isfinite(f2)])
                zs.append(self.ae.spk(m2, s2, None, p2 if self.ae.n_pitch else None))
            z = torch.cat(zs).mean(0, keepdim=True); body = self.ae.vmap(z)
        allf = np.concatenate(f0s)
        f0_med = float(np.median(allf)) if len(allf) else 110.0
        if refine:
            z = z.clone().requires_grad_(True)
            opt = torch.optim.Adam([z], lr=0.02)
            ms = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=240, n_mels=80, f_min=40, f_max=12000, power=1.0).to(DEV)
            rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt() + 1e-9
            Mr = ms(aud / rms(aud)); floor = Mr.amax() * 10 ** (-50 / 20)
            for _ in range(refine):
                st, _, body = self.ae(mel, ssl, z=z)
                y = resynthesize(self.r, st, body)[:, : aud.shape[1]]
                loss = (torch.log(ms(y / rms(y)) + floor) - torch.log(Mr + floor)).abs().mean() + 0.1 * z.pow(2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            z = z.detach()
        with torch.no_grad():
            st, _, body = self.ae(mel, ssl, z=z)
            torch.manual_seed(0)
            resyn = resynthesize(self.r, st, body)[0, : aud.shape[1]].cpu().numpy()
        return z, body, f0_med, resyn

    def speak(self, text, lang, body, f0_med):
        from eval_tts import frame_times, plan
        from make_examples import seg_inputs
        from tts_baseline import to_ipa
        j = {"name": "imit", "ipa": to_ipa(text, lang), "params": {}}
        segs = plan([j])["imit"]["segments"]
        with torch.no_grad():
            seg = seg_inputs(segs, self.planner.vocab, lang)
            h, logd = self.planner.encode(seg); d = torch.exp(logd)
            F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
            v, w = self.planner.decode(h, seg, d, t[None], t_start=0.11)
            v = v.clone(); v[..., 20] = v[..., 20] * (f0_med / 110.0)
            torch.manual_seed(0)
            return self.pipe(v, w, t, torch.tensor([f0_med], device=DEV), body)[0][0].cpu().numpy()


def norm(y):
    return (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)


def load24(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    return resample_poly(y, 3, 2) if sr == 16000 else (y if sr == 24000 else resample_poly(y, 24000, sr))


class SpeakerSim:
    """Speaker-verification embeddings (WavLM x-vector, microsoft/wavlm-base-plus-sv) and cosine similarity."""

    def __init__(self):
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        self.m = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(DEV).eval()

    @torch.no_grad()
    def emb(self, y24):
        x = self.fe(resample_poly(y24, 2, 3).astype(np.float32), sampling_rate=16000, return_tensors="pt").to(DEV)
        return torch.nn.functional.normalize(self.m(**x).embeddings, dim=-1)[0]

    def sim(self, a, b):
        return float((self.emb(a) * self.emb(b)).sum())


def demo(ae_path):
    from train_voice_ae_real import load_multi
    im = Imitator(ae_path)
    ss = SpeakerSim(); sims = []
    items, _ = load_multi()
    unseen = [it for it in items if it["split"] == "unseen"]
    picks, seen = [], set()
    for want in (("F", "fr"), ("M", "fr"), ("F", "en"), ("M", "en"), ("F", "en"), ("M", "en")):
        for it in unseen:
            if (it["gender"], it["lang"]) == want and it["speaker"] not in seen and len(it["audio"]) / 24000 >= 4:
                picks.append(it); seen.add(it["speaker"]); break
    texts = {"fr": "Bonjour, je suis une voix synthétique, et je parle avec ce corps.", "en": "Hello, I am a synthetic voice, speaking with this body."}
    out = "data/examples/imitate"; os.makedirs(out, exist_ok=True)
    rows = []
    au = lambda q: f'<audio controls preload="none" src="{q}"></audio>'
    for k, it in enumerate(picks):
        y = it["audio"][: 8 * 24000]                                        # the first 8 s of the recording
        others = [x["audio"][: 8 * 24000] for x in unseen if x["speaker"] == it["speaker"] and x["name"] != it["name"]][:4]
        z, body, f0m, resyn = im.voice(y, refine=0, more=others)
        sf.write(f"{out}/ref{k}.wav", norm(y), 24000); sf.write(f"{out}/resyn{k}.wav", norm(resyn), 24000)
        male = {kk: torch.tensor([v], device=DEV) for kk, v in dict(scale=1.0, pharynx=1.0, tongue_radius=2.25, lip_width=4.6, fold_length=1.0, open_phase=0.0).items()}
        y_tts = im.speak(texts[it["lang"]], it["lang"], body, f0m); y_def = im.speak(texts[it["lang"]], it["lang"], male, 110.0)
        sf.write(f"{out}/tts{k}.wav", norm(y_tts), 24000); sf.write(f"{out}/default{k}.wav", norm(y_def), 24000)
        s_imit, s_def, s_res = ss.sim(y, y_tts), ss.sim(y, y_def), ss.sim(y, resyn)
        sims.append((s_imit, s_def, s_res))
        desc = ", ".join(f"{kk} {body[kk].item():.2f}" for kk in VOICE_KEYS) + f", f0 {f0m:.0f} Hz | speaker similarity to the real voice: imitated {s_imit:.2f}, default {s_def:.2f}, resynthesis {s_res:.2f}"
        rows.append(f"<tr><td>{html.escape(it['speaker'])} ({it['gender']}, {it['lang']})<br><small>{html.escape(desc)}</small></td>"
                    f"<td>{au(f'imitate/ref{k}.wav')}</td><td>{au(f'imitate/resyn{k}.wav')}</td><td>{au(f'imitate/tts{k}.wav')}</td><td>{au(f'imitate/default{k}.wav')}</td></tr>")
        print(f"  {it['speaker']} ({it['gender']}, {it['lang']}): {desc}", flush=True)
    # voices sampled from the prior
    g = torch.Generator(device="cpu").manual_seed(3)
    srows = []
    for k in range(6):
        z = torch.randn(1, im.ae.z_dim, generator=g).to(DEV)
        with torch.no_grad():
            body = im.ae.vmap(z)
        f0m = float(110.0 + (1.0 - body["scale"].item()) / 0.26 * 140.0)      # a pitch that goes with the size (110 Hz male .. 250 Hz child)
        lang = "fr" if k % 2 == 0 else "en"
        sf.write(f"{out}/sample{k}.wav", norm(im.speak(texts[lang], lang, body, f0m)), 24000)
        desc = ", ".join(f"{kk} {body[kk].item():.2f}" for kk in VOICE_KEYS) + f", f0 {f0m:.0f} Hz"
        srows.append(f"<tr><td><small>{html.escape(desc)}</small></td><td>{au(f'imitate/sample{k}.wav')}</td></tr>")
    si = np.array(sims)
    print(f"speaker similarity (WavLM x-vector cosine) to the real voice, mean over {len(si)} unseen speakers: imitated TTS {si[:, 0].mean():.3f}, "
          f"default male TTS {si[:, 1].mean():.3f}, resynthesis {si[:, 2].mean():.3f}; imitated > default for {int((si[:, 0] > si[:, 1]).sum())}/{len(si)}", flush=True)
    open("data/examples/imitate.html", "w").write(f"""<!doctype html><meta charset="utf-8"><title>Imitation</title>
<style>body{{font:15px system-ui,sans-serif;margin:24px;max-width:1250px}} table{{border-collapse:collapse;margin-bottom:24px}}
td,th{{border:1px solid #d0d0d0;padding:6px;vertical-align:top}} th{{text-align:left;font-size:13px}} audio{{width:210px}}</style>
<h1>Voices through the physics</h1>
<p>Speakers held out of all training. The voice encoder reads a recording, infers the CHIMERA body (anatomy + glottis) and the pitch, and the
TTS speaks a new sentence with that body. Encoder: {html.escape(ae_path)}.</p>
<table><thead><tr><th>Speaker / inferred body</th><th>Real recording</th><th>Resynthesis through the physics</th><th>New sentence, imitated voice</th><th>Same sentence, default male voice</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<h2>New voices sampled from the latent prior</h2><table><tbody>{''.join(srows)}</tbody></table>""")
    print("wrote data/examples/imitate.html")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        ae = sys.argv[2] if len(sys.argv) > 2 else "data/voice_ae_real_v1.pt"
        return demo(ae)
    ref, text, lang, out = sys.argv[1:5]
    refine = int(sys.argv[sys.argv.index("--refine") + 1]) if "--refine" in sys.argv else 0
    ae = sys.argv[sys.argv.index("--ae") + 1] if "--ae" in sys.argv else "data/voice_ae_real_v1.pt"
    im = Imitator(ae)
    z, body, f0m, _ = im.voice(load24(ref), refine)
    print("inferred:", {k: round(v.item(), 3) for k, v in body.items()}, f"f0 {f0m:.0f} Hz")
    sf.write(out, norm(im.speak(text, lang, body, f0m)), 24000)
    print("wrote", out)


if __name__ == "__main__":
    main()
