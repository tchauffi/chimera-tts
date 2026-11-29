"""Audio snapshots of a neural planner through the differentiable pipeline, to follow training by ear.

usage: python scripts/stageB_samples.py <checkpoint> <out_dir> <label>     (one snapshot)
       or from train_stageB.py: Sampler(...).snapshot(planner, label)    (at every validation)
Each snapshot renders the same items with a fixed noise seed:
  t1..t4  fixed French sentences (planner's own predicted durations, as in eval_tts.py)
  v1, v2  two validation crops of real speech, with durations forced to the real word timings (as in training);
          the real recordings are written once as ref_v1.wav / ref_v2.wav for comparison
Writes <out_dir>/<label>_<item>.wav and regenerates <out_dir>/index.html (a table: rows = snapshots, columns = items).
"""
import html
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

from diff_chimera.planner import KINDS, Planner
from diff_chimera.renderer import CTRL_HZ
from tts_baseline import to_ipa

DEV = "cuda"
PAUSE = "‖"
TEXTS = ["Bonjour, je suis une voix synthétique.",
         "Il pourrait s'agir de la dernière grande réforme.",
         "Après un délicieux repas composé de fruits et d'eau fraîche.",
         "Ce passeport n'est pas le vôtre, dit-il au passager."]


def frame_times(F):
    k = torch.arange(1, F + 1, device=DEV, dtype=torch.float64)
    return (torch.ceil(7.5 * k) / CTRL_HZ).float()


def _plan(texts):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"name": f"t{i + 1}", "ipa": to_ipa(t, "fr"), "params": {}}, ensure_ascii=False) + "\n")
        path = f.name
    out = subprocess.run(["./exporter/target/release/plan_segments", path], capture_output=True, text=True, check=True).stdout
    return {json.loads(l)["name"]: json.loads(l)["segments"] for l in out.splitlines() if l.strip()}


def _plan_ipa(jobs):
    """jobs [{name, ipa, params}] -> {name: {"segments": [...]}} through exporter plan_segments only (no FDTD render)."""
    out = {}
    for i in range(0, len(jobs), 500):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for j in jobs[i:i + 500]:
                f.write(json.dumps({"name": j["name"], "ipa": j["ipa"], "params": j.get("params", {})}, ensure_ascii=False) + "\n")
            path = f.name
        res = subprocess.run(["./exporter/target/release/plan_segments", path], capture_output=True, text=True, check=True).stdout
        for line in res.splitlines():
            if line.strip():
                d = json.loads(line); out[d["name"]] = d
    return out


def _seg_text(segs, vocab):
    tok, kinds, stress, flags = [], [], [], []
    prev = segs[0]["t0"]
    for i, s in enumerate(segs):
        if s["t0"] > prev + 1e-6:
            tok.append(PAUSE); kinds.append(KINDS.index("pause")); stress.append(0); flags.append([0, 1, 0])
        word_final = i + 1 == len(segs) or segs[i + 1].get("word") != s.get("word")
        tok.append(s["ipa"]); kinds.append(KINDS.index(s["kind"]) if s["kind"] in KINDS else KINDS.index("?"))
        stress.append(0 if s["stress"] is None else int(s["stress"]) + 1); flags.append([float(s.get("nasal", False)), float(word_final), 0.0])
        prev = s["t1"]
    T = lambda x, dt=torch.long: torch.tensor([x], dtype=dt, device=DEV)
    return dict(tok=T([vocab.get(t, 0) for t in tok]), kind=T(kinds), stress=T(stress), flags=T(flags, torch.float32),
                mask=torch.ones(1, len(tok), dtype=torch.bool, device=DEV), params=torch.zeros(1, 26, device=DEV))


class Sampler:
    def __init__(self, pipe, out_dir, val_items=None, audio=None, seg_batch=None, forced_durations=None):
        self.pipe, self.out = pipe, out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.plans = _plan(TEXTS)
        self.val = (val_items or [])[:2]
        self.seg_batch, self.forced = seg_batch, forced_durations
        for k, d in enumerate(self.val):  # the real recordings, once
            p = f"{out_dir}/ref_v{k + 1}.wav"
            if not os.path.exists(p):
                y = audio[d["utt"]]
                s0 = int(round(d["audio_start"] * 16000))
                a = np.pad(y[max(0, s0): int(d["audio_end"] * 16000)], (max(0, -s0), 0))
                sf.write(p, (a / (np.abs(a).max() + 1e-9) * 0.6).astype(np.float32), 16000)

    @torch.no_grad()
    def snapshot(self, planner, label):
        was_training = planner.training
        planner.eval()
        rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        f0b = torch.tensor([110.0], device=DEV)
        for name, segs in self.plans.items():
            seg = _seg_text(segs, planner.vocab)
            h, logd = planner.encode(seg)
            d = torch.exp(logd)
            F = int(math.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
            v, w = planner.decode(h, seg, d, t[None], t_start=0.11)
            torch.manual_seed(0)
            self._write(f"{label}_{name}", self.pipe(v, w, t, f0b)[0][0])
        for k, item in enumerate(self.val):
            seg, member, pause, real, _ = self.seg_batch([item], planner.vocab)
            h, logd = planner.encode(seg)
            durs, _ = self.forced(logd, member, pause, real)
            F = int(math.ceil((item["audio_end"] - item["audio_start"]) / 0.01)); t = frame_times(F)
            v, w = planner.decode(h, seg, durs, t[None], t_start=0.11)
            torch.manual_seed(0)
            self._write(f"{label}_v{k + 1}", self.pipe(v, w, t, f0b)[0][0])
        torch.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1])
        planner.train(was_training)
        self._index()

    def _write(self, stem, y):
        y = y.float().cpu().numpy()
        sf.write(f"{self.out}/{stem}.wav", (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32), 24000)

    def _index(self):
        files = sorted(f for f in os.listdir(self.out) if f.endswith(".wav") and not f.startswith("ref_"))
        labels = sorted({f.rsplit("_", 1)[0] for f in files}, key=lambda s: (not s.startswith("step"), s))
        items = [f"t{i + 1}" for i in range(len(TEXTS))] + [f"v{k + 1}" for k in range(len(self.val))]
        heads = [html.escape(t) for t in TEXTS] + [html.escape(d["text"]) + " (real timing)" for d in self.val]
        au = lambda p: f'<audio controls preload="none" src="{p}"></audio>' if os.path.exists(f"{self.out}/{p}") else ""
        rows = [f"<tr><th>real recording</th>{''.join('<td></td>' for _ in TEXTS)}{''.join(f'<td>{au(f'ref_v{k + 1}.wav')}</td>' for k in range(len(self.val)))}</tr>"]
        for lb in labels:
            rows.append(f"<tr><th>{html.escape(lb)}</th>" + "".join(f"<td>{au(f'{lb}_{it}.wav')}</td>" for it in items) + "</tr>")
        page = f"""<!doctype html><meta charset="utf-8"><title>Stage B samples</title>
<style>body{{font:14px system-ui,sans-serif;margin:20px}} table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:4px;vertical-align:top}}
th{{text-align:left;font-weight:600}} thead th{{font-weight:400;font-size:12px;max-width:220px}} audio{{width:200px}}</style>
<h3>{html.escape(self.out)}</h3><table><thead><tr><th></th>{''.join(f'<th>{h}</th>' for h in heads)}</tr></thead><tbody>{''.join(rows)}</tbody></table>"""
        open(f"{self.out}/index.html", "w").write(page)


def main():
    from diff_chimera.geomnet import load_geomnet
    from diff_chimera.renderer import Pipeline, Renderer, load_calibration
    from train_stageB import forced_durations, seg_batch
    ck_path, out, label = sys.argv[1], sys.argv[2], sys.argv[3]
    data = torch.load("data/stageB_fr.pt", weights_only=False)
    va = [d for d in data if d["split"] == "val"][:2]
    audio = {d["utt"]: sf.read(f"data/corpora/mls_french_male/{d['utt']}.flac", dtype="float32")[0] for d in va}
    r = load_calibration(Renderer(geomnet=load_geomnet()), "data/renderer_calib_v6.pt")
    ck = torch.load(ck_path, weights_only=False)
    p = Planner(ck["vocab"]).to(DEV); p.load_state_dict(ck["state"])
    Sampler(Pipeline(r), out, va, audio, seg_batch, forced_durations).snapshot(p, label)
    print(f"wrote {out}/{label}_*.wav and {out}/index.html")


if __name__ == "__main__":
    main()
