"""Sing a song with the torch model, on the original CHIMERA's timing (plan from exporter/target/release/sing_dump).

usage: python scripts/sing.py [dir] [mode ...]      (default data/sing/daisy, mode base)
The song planner's phone timeline (plan.json) goes to the UI's TTS planner with its durations forced; the pitch track is
replaced by the melody (a 60 ms glide into each note, vibrato of 35 cents at 5.5 Hz fading in after 0.25 s of a held
note); then the UI stack (damped physics, enhancer, Vocos). Male body. Modes (the planner learned speech, not singing):
  base    the planner's own source tracks (speech breathing: the voice drops between words), speech lung pressure
  sung    singing source in the vowels of each phrase (rests > 0.25 s split phrases): breath gate held open, no extra
          abduction, lung pressure 9 cmH2O (the engine's singing setting); consonants keep the planner's voicing
  held    sung + steady vowels: inside every vowel longer than 0.25 s the articulator targets stop at their value
          0.1 s after its onset (the planner, stretched, drifts through a long vowel)
  engine  sung + the original CHIMERA's realized articulators (its sing planner) as stiff targets: the hybrid
Each mode writes <dir>/ours_<mode>.wav (enhancer 100 %), <dir>/ours_<mode>_enh50.wav, <dir>/ours_<mode>_physics.wav;
<dir>/original.wav is the engine. Env ENH: the enhancer (default the UI's); one with a singing domain (train_enhancer.py on
VocalSet pairs) is run in it. Env TAG: appended to the output names. With several modes: <dir>/modes_reel.wav (beeps: 1 original, 2.. the modes in order;
the first REEL_SECONDS (env, 14) of each).
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

DEV = "cuda"
SR = 24000
SUBST = {"ɫ": "l"}   # song-planner phones the TTS planner never saw
norm = lambda y: (y / (np.abs(y).max() + 1e-9) * 0.7).astype(np.float32)


class Singer:
    def __init__(self):
        from diff_chimera.app.neural import FILES, ROOT
        from diff_chimera.body import mix
        from diff_chimera.enhancer import load_enhancer
        from diff_chimera.geomnet import load_geomnet
        from diff_chimera.planner import load_planner
        from diff_chimera.renderer import Pipeline, Renderer, load_calibration
        from vocos import Vocos
        self.P = load_planner(str(ROOT / FILES["planner"]), DEV).eval()
        self.pipe = Pipeline(load_calibration(Renderer(geomnet=load_geomnet(str(ROOT / FILES["geomnet"]))), str(ROOT / FILES["renderer"])).to(DEV))
        self.speech_pressure = self.pipe.pressure
        self.G = load_enhancer(os.environ.get("ENH") or str(ROOT / FILES["enhancer"]), DEV)   # Env ENH: another enhancer
        self.dom = 2 if self.G.dom.num_embeddings > 2 else 1                                  # the singing domain if it has one
        zz = np.load(ROOT / FILES["pairs"]); self.z0 = torch.tensor(zz["z"][zz["split"] == "train"].mean(0), device=DEV)[None].float()
        self.voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
        self.male = {k: torch.tensor([v], device=DEV) for k, v in mix(0.0, 0.0).items()}

    @torch.no_grad()
    def sing(self, d, mode="base"):
        from diff_chimera.enhancer import level
        from diff_chimera.planner import KINDS
        from diff_chimera.voice_ae import voice_norm
        from eval_tts import frame_times
        plan = json.load(open(f"{d}/plan.json"))
        segs, notes = plan["segments"], plan["notes"]
        P = self.P
        tok, kinds, stress, flags, durs = [], [], [], [], []
        prev = segs[0]["t0"]
        for i, s in enumerate(segs):
            if s["t0"] > prev + 0.02:
                tok.append("‖"); kinds.append(KINDS.index("pause")); stress.append(0); flags.append([0, 1, 1]); durs.append(s["t0"] - prev)
            nxt = segs[i + 1]["t0"] if i + 1 < len(segs) else 1e9
            tok.append(SUBST.get(s["ipa"], s["ipa"])); kinds.append(KINDS.index(s["kind"]) if s["kind"] in KINDS else KINDS.index("?"))
            stress.append(0 if s["stress"] is None else int(s["stress"]) + 1)
            flags.append([0.0, float(nxt > s["t1"] + 0.02 or i + 1 == len(segs)), 1.0])
            durs.append(s["t1"] - s["t0"]); prev = s["t1"]
        T = lambda x, dt=torch.long: torch.tensor([x], dtype=dt, device=DEV)
        seg = dict(tok=T([P.vocab.get(t, 0) for t in tok]), kind=T(kinds), stress=T(stress), flags=T(flags, torch.float32),
                   mask=torch.ones(1, len(tok), dtype=torch.bool, device=DEV), params=torch.zeros(1, 26, device=DEV), voice=voice_norm(self.male))
        F = int(np.ceil((plan["end"] + 0.4) / 0.01)); t = frame_times(F); tf = t.cpu().numpy()

        # the melody
        midi = np.full(F, notes[0]["midi"], dtype=np.float64); since = np.zeros(F)
        for n in notes:
            on = tf >= n["t"] - 0.04
            midi[on] = n["midi"]; since[on] = tf[on] - n["t"]
        midi = gaussian_filter1d(midi, 3.0)
        vib = 0.35 * np.sin(2 * np.pi * 5.5 * since) * np.clip((since - 0.25) / 0.3, 0, 1)
        f0 = 440.0 * 2 ** ((midi + vib - 69) / 12)

        h, _ = P.encode(seg)
        v, w = P.decode(h, seg, torch.tensor([durs], device=DEV, dtype=torch.float32), t[None], t_start=segs[0]["t0"])
        v, w = v.clone(), w.clone()
        v[..., 20] = torch.tensor(f0, device=DEV, dtype=torch.float32)[None]
        w[..., 20] = torch.clamp(w[..., 20], min=6.0)
        pressure = self.speech_pressure
        if mode in ("sung", "held", "engine"):
            # phrases: runs of segments without a rest > 0.25 s; the gate opens 50 ms before a phrase, closes at its end
            sing_on = np.zeros(F, bool); p0 = segs[0]["t0"]; last = segs[0]["t1"]
            for s in segs[1:] + [None]:
                if s is None or s["t0"] - last > 0.25:
                    sing_on[(tf >= p0 - 0.05) & (tf <= last)] = True
                    if s is not None:
                        p0 = s["t0"]
                if s is not None:
                    last = s["t1"]
            # only inside vowels (+-20 ms): consonants keep the planner's own voicing (voiceless ones need the folds apart)
            vow = np.zeros(F, bool)
            for s_ in segs:
                if s_["kind"] == "vowel":
                    vow[(tf >= s_["t0"] - 0.02) & (tf <= s_["t1"] + 0.02)] = True
            on = torch.tensor(sing_on & vow, device=DEV)[None]
            v[..., 19] = torch.where(on, torch.ones_like(v[..., 19]), v[..., 19]); w[..., 19] = torch.where(on, torch.full_like(w[..., 19], 2.0), w[..., 19])
            v[..., 17] = torch.where(on, torch.zeros_like(v[..., 17]), v[..., 17]); w[..., 17] = torch.where(on, torch.full_like(w[..., 17], 2.0), w[..., 17])
            pressure = 9.0
        if mode == "held":
            for s in segs:
                if s["kind"] == "vowel" and s["t1"] - s["t0"] > 0.25:
                    k0 = int(np.searchsorted(tf, s["t0"] + 0.1)); k1 = int(np.searchsorted(tf, s["t1"] - 0.06))
                    if k1 > k0:
                        v[:, k0:k1, :17] = v[:, k0:k0 + 1, :17]; w[:, k0:k1, :17] = w[:, k0:k0 + 1, :17]
        if mode == "engine":
            xe = np.fromfile(f"{d}/original.frames", dtype="<f4").reshape(-1, 17)
            n = min(F, len(xe))
            v[0, :n, :17] = torch.tensor(xe[:n], device=DEV); w[0, :n, :17] = 6.0

        # the physics in 6 s windows (memory), each started 0.5 s early so the articulators settle, 50 ms crossfades
        torch.manual_seed(0)
        self.pipe.pressure = pressure
        win, pre, xf = 600, 50, 5
        y = torch.zeros(F * 240, device=DEV)
        for a0 in range(0, F, win):
            s0 = max(0, a0 - pre); a1 = min(F, a0 + win + xf)
            yy = self.pipe(v[:, s0:a1], w[:, s0:a1], t[s0:a1], torch.tensor([110.0], device=DEV), self.male)[0][0]
            yy = yy[(a0 - s0) * 240:]
            n = min(len(yy), (a1 - a0) * 240)
            ramp = torch.ones(n, device=DEV)
            if a0 > 0:
                ramp[: xf * 240] = torch.linspace(0, 1, xf * 240, device=DEV)
                y[a0 * 240: a0 * 240 + xf * 240] *= torch.linspace(1, 0, xf * 240, device=DEV)
            y[a0 * 240: a0 * 240 + n] += yy[:n] * ramp
            torch.cuda.empty_cache()
        self.pipe.pressure = self.speech_pressure
        m = self.voc.feature_extractor(level(y[None]))
        me = self.G(m, self.z0, torch.tensor([self.dom], device=DEV))
        out = {}
        for tag, a in (("", 1.0), ("_enh50", 0.5)):
            out[tag] = self.voc.decode(m + a * (me - m))[0, : y.shape[0]].float().cpu().numpy()
        out["_physics"] = y.float().cpu().numpy()
        for tag, yy in out.items():
            sf.write(f"{d}/ours_{mode}{os.environ.get('TAG', '')}{tag}.wav", norm(yy), SR)
        return out[""]


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "data/sing/daisy"
    modes = sys.argv[2:] or ["base"]
    y0 = norm(resample_poly(np.fromfile(f"{d}/original.f32", dtype="<f4"), 1, 2).astype(np.float32))
    sf.write(f"{d}/original.wav", y0, SR)
    S = Singer()
    outs = [S.sing(d, m) for m in modes]
    if len(modes) > 1:
        def beeps(n):
            tt = np.arange(int(0.08 * SR)) / SR; bb = (0.25 * np.sin(2 * np.pi * 880 * tt)).astype(np.float32)
            return np.concatenate(sum([[bb, np.zeros(int(0.08 * SR), np.float32)] for _ in range(n)], []))
        cut = int(float(os.environ.get("REEL_SECONDS", "14")) * SR)
        gap = np.zeros(int(0.5 * SR), np.float32)
        reel = []
        for i, y in enumerate([y0] + [norm(o) for o in outs]):
            reel += [beeps(i + 1), gap, y[:cut], gap]
        sf.write(f"{d}/modes_reel.wav", np.concatenate(reel), SR)
        print(f"-> {d}/modes_reel.wav (1 original, then {', '.join(modes)})")
    else:
        sf.write(f"{d}/reel.wav", np.concatenate([y0, np.zeros(int(0.8 * SR), np.float32), norm(outs[0])]), SR)
        print(f"-> {d}/ours_{modes[0]}.wav, {d}/reel.wav (original, then ours)")


if __name__ == "__main__":
    main()
