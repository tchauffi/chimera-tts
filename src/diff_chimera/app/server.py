"""Local UI server for the differentiable CHIMERA vowel model.

    python -m diff_chimera.app [--port 8765] [--ref data/ref.json]

Serves a single page (static/index.html) and a small JSON API:
  GET  /api/info                      slider ranges, frequency grid
  POST /api/frame   {artic}           tract geometry, area function, |H(f)|, formants
  POST /api/render  {artic, f0}       WAV from the Rust FDTD voice (needs the exporter build)
  POST /api/fit?t=..&mode=quick|refine&steps=..   body = audio file bytes; fits articulators (incl. velum) at time t
  GET  /api/neural/info, POST /api/neural/speak, POST /api/neural/voice   the Neural mode (neural.py)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf
import torch

from ..correction import load_correction
from ..fitting import FREE, HI, LO, SR, WIN, estimate_f0, fit_one, harmonic_levels, peaks, refine_f0, to_artic
from ..harmonics import lstsq_gain_tilt, predict_db
from ..inversion import encoder_input, load_encoder, pad_harmonics
from ..model import ChimeraVowel
from ..tract import NEUTRAL
from .neural import Neural

STATIC = Path(__file__).parent / "static"
CAM = dict(tb_x="tbX", tb_y="tbY", tt_x="ttX", tt_y="ttY", tt_curl="ttCurl", lip_ap="lipAp", lip_prot="lipProt", lip_width="lipWidth")
EXTRA = dict(  # sliders beyond the 7 fitted articulators: (lo, hi)
    tt_x=(5.5, 7.2), tt_y=(6.3, 8.3), lip_ap=(-0.3, 2.2), tt_curl=(0.0, 1.0), lip_width=(0.0, 1.0), velum=(-0.15, 1.0),
    labiodental=(0.0, 1.0), lateral=(0.0, 1.0), dorsum=(0.0, 0.8), epilarynx=(0.0, 1.0), ventricular=(0.0, 1.0),
)
LOCK = threading.Lock()  # the torch model is shared: one request at a time
ROOT = Path(__file__).resolve().parents[3]
RENDER_BIN = ROOT / "exporter/target/release/render_vowel"
SPEAK_BIN = ROOT / "exporter/target/release/speak"
DICT = ROOT / "third_party/chimera-vocal-synth/public/data/cmudict.txt.gz"


class App:
    def __init__(self, ref: str):
        self.model = ChimeraVowel(ref)
        try:  # learned parts (data/encoder.pt, data/correction.pt); the fit degrades gracefully without them
            self.enc, self.corr = load_encoder(), load_correction()
        except (FileNotFoundError, RuntimeError):
            self.enc = self.corr = None

    def info(self):
        ranges = {k: [LO[k], HI[k]] for k in FREE} | {k: list(v) for k, v in EXTRA.items()}
        return dict(ranges=ranges, neutral=NEUTRAL, fitted=FREE, freqs=self.model.freqs.tolist(), can_render=RENDER_BIN.exists(), can_speak=SPEAK_BIN.exists() and DICT.exists())

    def _artic(self, d: dict) -> dict:
        return {**NEUTRAL, **{k: float(v) for k, v in d.items() if k in NEUTRAL}}

    def frame(self, artic: dict):
        a = self._artic(artic)
        with LOCK, torch.no_grad():
            fr = self.model.tract.frame(a)
            mag = self.model([a])[0]
        pts = lambda t: t.tolist()
        db = (20 * torch.log10(mag)).tolist()
        return dict(
            outer=pts(fr["outer"]), inner=pts(fr["inner"]), glottis=pts(fr["glottis"]), tip=pts(fr["tip"]),
            ray_inner=pts(fr["ray_inner"]), ray_outer=pts(fr["ray_outer"]),
            d=fr["d"].tolist(), area=fr["area"].tolist(), s=fr["s"].tolist(), region=fr["region"].tolist(),
            length=float(fr["length"]), lip_area=float(fr["lip_area"]), velum_port=float(fr["velum_port"]),
            **{k: pts(fr[k]) for k in ("b", "ul_edge", "ll_edge", "lower_teeth", "upper_lip", "lower_lip", "vel_oral", "blade", "under", "floor", "palate", "jaw_pivot")},
            tongue_r=float(fr["tongue_r"]), jaw_phi=float(fr["jaw_phi"]),
            db=db, formants=[round(x) for x in peaks(self.model.freqs, mag)[:5]],
        )

    def render(self, artic: dict, f0: float) -> bytes:
        if not RENDER_BIN.exists():
            raise RuntimeError("render_vowel not built: cd exporter && cargo build --release")
        a = self._artic(artic)
        with tempfile.TemporaryDirectory() as d:
            jobs = {"f0": f0, "seconds": 1.4, "body": "male", "jobs": [{"name": "v", "artic": {CAM.get(k, k): v for k, v in a.items()}}]}
            Path(d, "jobs.json").write_text(json.dumps(jobs))
            subprocess.run([str(RENDER_BIN), f"{d}/jobs.json", f"{d}/w"], check=True)
            x = np.fromfile(f"{d}/w/v.f32", dtype="<f4")[int(0.25 * 48000):]
        x = x / (np.abs(x).max() + 1e-9) * 0.6
        fade = int(0.04 * 48000)
        x[:fade] *= np.linspace(0, 1, fade); x[-fade:] *= np.linspace(1, 0, fade)
        buf = io.BytesIO()
        sf.write(buf, x, 48000, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def speak(self, text: str, body: str):
        """Text -> speech with the FDTD voice, plus the articulator trajectory it followed."""
        if not SPEAK_BIN.exists() or not DICT.exists():
            raise RuntimeError("speak not built: cd exporter && cargo build --release")
        text = text.strip()[:400]
        if not text:
            raise ValueError("type something to read")
        body = body if body in ("male", "female", "child") else "male"
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([str(SPEAK_BIN), d, text, body, str(DICT)], capture_output=True, timeout=120)
            if r.returncode != 0:
                raise RuntimeError(r.stderr.decode()[:200] or "speech failed")
            x = np.fromfile(f"{d}/speech.f32", dtype="<f4")
            meta = json.loads(Path(d, "speech.json").read_text())
        x = x / (np.abs(x).max() + 1e-9) * 0.7
        buf = io.BytesIO()
        sf.write(buf, x, 48000, format="WAV", subtype="PCM_16")
        meta["artic"] = np.round(np.asarray(meta["artic"]), 4).tolist()
        meta["wav"] = base64.b64encode(buf.getvalue()).decode()
        return meta

    def fit(self, audio: bytes, t: float, mode: str = "refine", steps: int = 60, restarts: int = 4):
        """Fit the articulators (incl. velum) to the vowel at time t.

        mode 'quick': encoder proposals only (about 0.1 s). 'refine': proposals, then `steps` of gradient
        descent through the differentiable model (several seconds). Without the trained nets, falls back to
        gradient descent from neutral with random restarts.
        """
        t_start = time.time()
        proc = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"], input=audio, capture_output=True)
        if proc.returncode != 0:
            raise ValueError("could not decode audio: " + proc.stderr.decode()[:200])
        y = np.frombuffer(proc.stdout, dtype="<f4").astype(np.float64)
        y /= np.abs(y).max() + 1e-9
        c = int(t * SR)
        if c - WIN // 2 < 0 or c + WIN // 2 > len(y):
            raise ValueError(f"time {t:.2f}s is outside the recording ({len(y) / SR:.2f}s)")
        seg = y[c - WIN // 2: c + WIN // 2]
        f0 = float(refine_f0(seg, estimate_f0(y[c - 512: c + 512])))
        if not 70 <= f0 <= 300:
            raise ValueError(f"no clear pitch at t={t:.2f}s (estimated {f0:.0f} Hz): pick a steady voiced vowel")
        fq, db = harmonic_levels(seg, f0)
        fq_t, db_t = torch.tensor(fq), torch.tensor(db)
        gen = torch.Generator().manual_seed(0)
        with LOCK:
            if self.enc is not None:
                with torch.no_grad():
                    P = pad_harmonics([fq], [db], [f0])
                    inits = list(self.enc(encoder_input(P[1], P[3], P[0], P[2]))[0])
                n = 0 if mode == "quick" else min(steps, 100)
                _, data, u = fit_one(self.model, fq_t, db_t, f0, n, 0, 10.0, 5.0, gen, corr=self.corr, inits=inits, lr=0.03)
            else:
                _, data, u = fit_one(self.model, fq_t, db_t, f0, min(steps, 150), restarts, 10.0, 5.0, gen)
            with torch.no_grad():
                mag = self.model([to_artic(u)], freqs=fq_t)[0]
                formants = [round(x) for x in peaks(self.model.freqs, self.model([to_artic(u)])[0])[:4]]
        base = predict_db(mag, fq_t, torch.tensor(0.0), torch.tensor(0.0), f0)
        if self.corr is not None:
            with torch.no_grad():
                base = base + self.corr(u[None], torch.tensor([f0], dtype=torch.float64), fq_t[None], base[None], torch.ones(1, len(fq)))[0]
        g, tl = lstsq_gain_tilt(base, db_t, fq_t, f0)
        fit_db = (base + g + tl * torch.log2(fq_t / f0)).numpy()
        artic = {k: LO[k] + (HI[k] - LO[k]) * u[i].item() for i, k in enumerate(FREE)}
        return dict(t=t, f0=f0, rmse=data**0.5, tilt=float(tl), artic=artic, formants=formants, mode=mode, seconds=time.time() - t_start,
                    learned=self.enc is not None, freqs=fq.tolist(), measured=(db - db.mean()).tolist(), fitted=(fit_db - fit_db.mean()).tolist())


def make_handler(app: App):
    neural = Neural()

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/info":
                return self._json(app.info())
            if path == "/api/neural/info":
                return self._json(neural.info())
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n)
            try:
                if u.path == "/api/frame":
                    return self._json(app.frame(json.loads(body)["artic"]))
                if u.path == "/api/render":
                    j = json.loads(body)
                    return self._send(200, app.render(j["artic"], float(j.get("f0", 110))), "audio/wav")
                if u.path == "/api/speak":
                    j = json.loads(body)
                    return self._json(app.speak(str(j.get("text", "")), str(j.get("body", "male"))))
                if u.path == "/api/neural/speak":
                    return self._json(neural.speak(json.loads(body)))
                if u.path == "/api/neural/voice":
                    return self._json(neural.voice(body))
                if u.path == "/api/fit":
                    q = {k: v[0] for k, v in parse_qs(u.query).items()}
                    steps, restarts = min(int(q.get("steps", 60)), 400), min(int(q.get("restarts", 4)), 6)
                    return self._json(app.fit(body, float(q["t"]), q.get("mode", "refine"), steps, restarts))
            except (ValueError, RuntimeError, KeyError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                return self._json({"error": str(e)}, 400)
            self._send(404, b"not found", "text/plain")

        def log_message(self, *a):
            pass

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ref", default="data/ref.json")
    a = ap.parse_args()
    app = App(a.ref)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(app))
    print(f"CHIMERA (torch) UI on http://127.0.0.1:{a.port}  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
