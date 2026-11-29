"""Neural mode for the original UI: text -> trained planner -> differentiable physics (any body) -> optional enhancer.

Endpoints (server.py):
  GET  /api/neural/info                          what is available (models found), presets
  POST /api/neural/speak  {text, lang, body: {female, child} | voice_id, f0?, enhance, strength}
       -> {wav (base64 WAV, 24 kHz), sr, frames: {names, x [F][17], f0 [F], gate [F]} at 100 Hz (row k at (k+1)*10 ms),
           words: [{word, t0, t1}], body (6 parameters), f0, seconds}
  POST /api/neural/voice  body = audio bytes -> {voice_id, body (6 parameters), f0, mix: {female, child}} (imitation)
Models are loaded on the first request (planner v5, renderer with the breathy pulse and GeomNet v2, voice autoencoder v4,
enhancer + Vocos). One request at a time (the GPU models are shared).
"""
from __future__ import annotations

import base64
import io
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[3]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
F0_DEFAULT = {"male": 110.0, "female": 200.0, "child": 250.0}
BREATH_BLEND = 0.0    # share of the breath gate from the stage C prosody planner (0.75 fooled the realism metric with audible breath artefacts: rejected by listening)
FILES = dict(planner="data/planner_stageC_zB2.pt", prosody="data/planner_stageC_prosody.pt", geomnet="data/geomnet_body.pt", renderer="data/renderer_losses.pt",
             voice_ae="data/voice_ae_real_z64all.pt", enhancer="data/enhancer_damped.pt", pairs="data/enh/zmean_damped.npz")   # pairs: the enhancer's average voice code (z of its training pairs, mean; or a pairs file)
# env overrides (scripts that render with candidate models, e.g. the video): NEURAL_PLANNER, NEURAL_ENHANCER, NEURAL_VOICE_AE, NEURAL_PAIRS
import os as _os
for _k, _env in (("planner", "NEURAL_PLANNER"), ("enhancer", "NEURAL_ENHANCER"), ("voice_ae", "NEURAL_VOICE_AE"), ("pairs", "NEURAL_PAIRS")):
    if _os.environ.get(_env):
        FILES[_k] = _os.environ[_env]


def _mix_weights(female, child):
    return {"male": (1 - child) * (1 - female), "female": (1 - child) * female, "child": child}


class Neural:
    def __init__(self):
        self.lock = threading.Lock()
        self.ready = False
        self.voices = {}

    def info(self):
        have = {k: (ROOT / v).exists() for k, v in FILES.items()}
        return dict(available=have["planner"] and have["geomnet"] and have["renderer"], enhancer=have["enhancer"], imitation=have["voice_ae"],
                    loaded=self.ready, langs=["fr", "en"], device=DEV)

    def _load(self):
        if self.ready:
            return
        sys.path.insert(0, str(ROOT / "scripts"))
        from ..geomnet import load_geomnet
        from ..planner import Planner
        from ..renderer import Pipeline, Renderer, load_calibration
        r = load_calibration(Renderer(geomnet=load_geomnet(str(ROOT / FILES["geomnet"]))), str(ROOT / FILES["renderer"])).to(DEV)
        for p in r.parameters():
            p.requires_grad_(False)
        self.pipe = Pipeline(r)
        from ..planner import load_planner
        self.planner = load_planner(str(ROOT / FILES["planner"]), DEV).eval()
        # a planner with a voice-style input speaks with the average style code of the training recordings
        self.style = None
        if getattr(self.planner, "n_style", 0):
            import glob as _glob
            # data/style-mean.npz: the average code (released); else every recording's code (data/style_*.npz)
            fs = [str(ROOT / "data/style-mean.npz")] if (ROOT / "data/style-mean.npz").exists() else sorted(_glob.glob(str(ROOT / "data/style_*.npz")))
            mus = [np.load(f)["mu"] for f in fs]
            self.style = torch.tensor(np.concatenate(mus).mean(0), device=DEV, dtype=torch.float32)[None]
        # real speech's breath envelope (stage C prosody planner): +1.25 realism at equal WER when blended at 75 %
        self.prosody = load_planner(str(ROOT / FILES["prosody"]), DEV).eval() if (ROOT / FILES["prosody"]).exists() else None
        self.ae = self.voc = self.G = None
        if (ROOT / FILES["voice_ae"]).exists():
            from ..s2s import MelFeatures, SSLFeatures
            from ..voice_ae import load_voice_ae
            self.ae = load_voice_ae(str(ROOT / FILES["voice_ae"]), DEV); self.feats = MelFeatures().to(DEV); self.ssl = SSLFeatures(DEV)
        if (ROOT / FILES["enhancer"]).exists():
            from vocos import Vocos
            from ..enhancer import load_enhancer
            self.G = load_enhancer(str(ROOT / FILES["enhancer"]), DEV)
            self.voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()
            z = np.load(ROOT / FILES["pairs"])
            self.z_default = torch.tensor(z["z"][z["split"] == "train"].mean(0), device=DEV, dtype=torch.float32)[None]
        self.vsrc = None
        if _os.environ.get("NEURAL_KNOBS", "1") != "0" and getattr(self.planner, "n_extra", 0) and self.ae is not None and getattr(self.ae, "vsrc", False) and self.G is not None:
            # a planner trained on a knobs autoencoder's states: its per-voice source knobs at the average voice code
            # (the enhancer's z space is that autoencoder's when NEURAL_PAIRS points at its pairs)
            from ..voice_ae import VSRC_KEYS
            with torch.no_grad():
                vm_ = self.ae.vmap(self.z_default)
            self.vsrc = {k: vm_[k].reshape(1) for k in VSRC_KEYS}
        self.ready = True

    # ------------------------------------------------------------------ text -> tracks
    def _plan(self, text, lang):
        import json
        import subprocess
        import tempfile
        from tts_baseline import to_ipa
        ipa = to_ipa(text, lang)
        if not ipa.strip():
            raise ValueError("nothing to say (the text has no pronounceable words)")
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"name": "n", "ipa": ipa, "params": {}}, ensure_ascii=False) + "\n")
            path = f.name
        out = subprocess.run([str(ROOT / "exporter/target/release/plan_segments"), path], capture_output=True, text=True, check=True, timeout=60).stdout
        return json.loads(out.splitlines()[0])["segments"], ipa

    def _body(self, req):
        from ..body import mix
        vid = req.get("voice_id")
        if vid:
            if vid not in self.voices:
                raise ValueError("unknown voice (imitate the recording again)")
            v = self.voices[vid]
            return {k: torch.tensor([val], device=DEV) for k, val in v["body"].items()}, v["f0"], v["z"]
        b = req.get("body") or {}
        fe, ch = float(b.get("female", 0.0)), float(b.get("child", 0.0))
        w = _mix_weights(fe, ch)
        f0 = sum(w[k] * F0_DEFAULT[k] for k in w)
        return {k: torch.tensor([val], device=DEV) for k, val in mix(fe, ch).items()}, f0, None

    @torch.no_grad()
    def speak(self, req):
        with self.lock:
            self._load()
            from ..planner import KINDS
            from ..renderer import SourceDynamics
            t0 = time.time()
            text, lang = str(req.get("text", "")).strip(), str(req.get("lang", "fr"))
            if lang not in ("fr", "en"):
                raise ValueError("language must be fr or en")
            if not text or len(text) > 400:
                raise ValueError("text must be 1-400 characters")
            segs, ipa = self._plan(text, lang)
            body, f0, z = self._body(req)
            if req.get("f0"):
                f0 = float(req["f0"])
            # segments -> planner inputs (as make_examples.seg_inputs)
            tok, kinds, stress, flags, word_of = [], [], [], [], []
            prev = segs[0]["t0"]; en = float(lang == "en")
            for i, s in enumerate(segs):
                if s["t0"] > prev + 1e-6:
                    tok.append("‖"); kinds.append(KINDS.index("pause")); stress.append(0); flags.append([0, 1, en]); word_of.append(-1)
                wf = i + 1 == len(segs) or segs[i + 1].get("word") != s.get("word")
                tok.append(s["ipa"]); kinds.append(KINDS.index(s["kind"]) if s["kind"] in KINDS else KINDS.index("?"))
                stress.append(0 if s["stress"] is None else int(s["stress"]) + 1); flags.append([float(s.get("nasal", False)), float(wf), en])
                word_of.append(s.get("word", -1) if s.get("word") is not None else -1)
                prev = s["t1"]
            T = lambda x, dt=torch.long: torch.tensor([x], dtype=dt, device=DEV)
            vocab = self.planner.vocab
            seg = dict(tok=T([vocab.get(t, 0) for t in tok]), kind=T(kinds), stress=T(stress), flags=T(flags, torch.float32),
                       mask=torch.ones(1, len(tok), dtype=torch.bool, device=DEV), params=torch.zeros(1, 26, device=DEV))
            if getattr(self.planner, "n_voice", 0):
                from ..voice_ae import voice_norm
                seg["voice"] = voice_norm(body)
            if self.style is not None:
                seg["style"] = self.style
            h, logd = self.planner.encode(seg); d = torch.exp(logd)
            F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01))
            k = torch.arange(1, F + 1, device=DEV, dtype=torch.float64); t = (torch.ceil(7.5 * k) / 750.0).float()
            v, w = self.planner.decode(h, seg, d, t[None], t_start=0.11)
            extra = self.planner.last_extra if getattr(self.planner, "n_extra", 0) and self.vsrc is not None else None   # Env NEURAL_KNOBS=0: neither
            v, w = v.clone(), w.clone()
            breath = float(req.get("breath", BREATH_BLEND))
            if self.prosody is not None and breath > 0:
                from ..planner import CONTROL_NAMES
                from ..voice_ae import voice_norm
                segp = dict(seg); segp["voice"] = voice_norm(body)
                hp, _ = self.prosody.encode(segp)
                vp, wp = self.prosody.decode(hp, segp, d, t[None], t_start=0.11)
                bi = CONTROL_NAMES.index("breath")
                v[..., bi] = (1 - breath) * v[..., bi] + breath * vp[..., bi]; w[..., bi] = (1 - breath) * w[..., bi] + breath * wp[..., bi]
            v[..., 20] = v[..., 20] * (f0 / 110.0)
            torch.manual_seed(0)
            y, x, src = self.pipe(v, w, t, torch.tensor([f0], device=DEV), body if self.vsrc is None else dict(body) | self.vsrc, extra)
            y = y[0]
            if not torch.isfinite(y).all():
                raise RuntimeError("the synthesis produced non-finite samples")
            enhance = bool(req.get("enhance")) and self.G is not None
            if enhance:
                from ..enhancer import level
                a = float(np.clip(float(req.get("strength", 1.0)), 0.0, 1.0))
                m = self.voc.feature_extractor(level(y[None]))
                me = self.G(m, z if z is not None else self.z_default, torch.tensor([1], device=DEV))
                y = self.voc.decode(m + a * (me - m))[0, : y.shape[0]]
            y = y.float().cpu().numpy()
            y = (y / (np.abs(y).max() + 1e-9) * 0.7).astype(np.float32)
            buf = io.BytesIO(); sf.write(buf, y, 24000, format="WAV", subtype="PCM_16")
            # word timings: cumulative durations from t_start
            starts = 0.11 + torch.cumsum(d[0], 0) - d[0]
            words, cur = [], None
            wtoks = text.split()
            for i_, wi in enumerate(word_of):
                if wi < 0:
                    cur = None; continue
                a0, a1 = float(starts[i_]), float(starts[i_] + d[0, i_])
                if cur is not None and cur["i"] == wi:
                    cur["t1"] = a1
                else:
                    cur = dict(i=wi, word=wtoks[wi] if wi < len(wtoks) else "", t0=a0, t1=a1); words.append(cur)
            from ..geomnet import ENGINE_NAMES
            return dict(wav=base64.b64encode(buf.getvalue()).decode(), sr=24000, ipa=ipa,
                        frames=dict(names=ENGINE_NAMES, x=np.round(x[0].cpu().numpy(), 4).tolist(), f0=np.round(src["f0"][0].cpu().numpy(), 1).tolist(),
                                    gate=np.round(src["gate"][0].cpu().numpy(), 3).tolist()),
                        words=[{"word": w_["word"], "t0": round(w_["t0"], 3), "t1": round(w_["t1"], 3)} for w_ in words],
                        body={kk: round(float(vv), 4) for kk, vv in body.items()}, f0=round(f0, 1), enhanced=enhance, seconds=round(time.time() - t0, 2))

    # ------------------------------------------------------------------ imitation
    @torch.no_grad()
    def voice(self, data: bytes):
        with self.lock:
            self._load()
            if self.ae is None:
                raise RuntimeError("no voice autoencoder (data/voice_ae_real_z64all.pt)")
            import librosa
            from scipy.signal import resample_poly
            from ..body import mix
            from ..s2s import ssl_to_frames
            from ..voice_ae import pitch_stats
            y, sr = sf.read(io.BytesIO(data), dtype="float32")
            if y.ndim > 1:
                y = y.mean(1)
            y = y[: sr * 20]
            if len(y) < sr * 1.5:
                raise ValueError("the recording is too short (at least 1.5 s of speech)")
            y24 = resample_poly(y, 24000, sr).astype(np.float32) if sr != 24000 else y
            n = len(y24) // 240; y24 = y24[: n * 240]
            y16 = resample_poly(y24, 2, 3).astype(np.float32)
            aud = torch.tensor(y24, device=DEV)[None]
            hs = torch.tensor(self.ssl(y16).astype(np.float32), device=DEV)[None]
            f0, _, _ = librosa.pyin(y16.astype(np.float64), fmin=60, fmax=450, sr=16000, frame_length=1024, hop_length=160)
            f0 = f0[1:n + 1]
            ps = pitch_stats(torch.tensor(np.nan_to_num(f0, nan=100.0), device=DEV, dtype=torch.float32)[None], torch.tensor(np.isfinite(f0), device=DEV)[None])
            z, body = self.ae.encode_voice(self.feats(aud, n), ssl_to_frames(hs, n), None, ps if self.ae.n_pitch else None)
            f0m = float(np.nanmedian(f0)) if np.isfinite(f0).any() else 110.0
            b = {k: float(v) for k, v in body.items()}
            # the closest male/female/child blend, for the UI's body pad (synthesis uses the exact parameters)
            keys = list(b); best, bm = 1e9, (0.0, 0.0)
            for fe in np.linspace(0, 1, 21):
                for ch in np.linspace(0, 1, 21):
                    m_ = mix(fe, ch)
                    e = sum(((m_[k_] - b[k_]) / (abs(b[k_]) + 1e-3)) ** 2 for k_ in keys)
                    if e < best:
                        best, bm = e, (float(fe), float(ch))
            vid = uuid.uuid4().hex[:12]
            self.voices[vid] = dict(body=b, f0=f0m, z=z)
            return dict(voice_id=vid, body={k: round(v, 4) for k, v in b.items()}, f0=round(f0m, 1), mix={"female": round(bm[0], 2), "child": round(bm[1], 2)})
