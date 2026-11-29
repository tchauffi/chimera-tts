"""Render the stage-B planner's sentences with different bodies through the body-conditioned pipeline (GeomNet v2).

usage: python scripts/body_demo.py [planner checkpoint]   (default data/planner_stageB_v5.pt)
Bodies: the male, female and child presets and two blends (body.mix); the planner's f0 track is scaled from its 110 Hz
base to each body's default f0 (blended like the exporter's default_f0). Also checks that the default path (no body,
GeomNet v1) still reproduces data/examples/planner_stageB_v5/fr0.wav.
Writes data/examples/bodies/<body>_<item>.wav and data/examples/bodies.html.
"""
import html
import os
import sys

os.environ.setdefault("EVAL_OUT", "data/examples")

import numpy as np
import soundfile as sf
import torch

from diff_chimera.body import mix
from diff_chimera.geomnet import load_geomnet
from diff_chimera.planner import Planner
from diff_chimera.renderer import Pipeline, Renderer, load_calibration
from eval_tts import frame_times, plan
from make_examples import TEXTS, norm, seg_inputs
from tts_baseline import to_ipa

DEV = "cuda"
OUT = "data/examples"
BODIES = {"male": (0.0, 0.0), "female": (1.0, 0.0), "child": (0.0, 1.0), "blend_m50_f50": (0.5, 0.0), "blend_f50_c50": (1.0, 0.5)}
F0_DEFAULT = {"male": 110.0, "female": 200.0, "child": 250.0}


def default_f0(female, child):
    w = {"male": (1 - child) * (1 - female), "female": (1 - child) * female, "child": child}
    return sum(w[b] * F0_DEFAULT[b] for b in w)


def main():
    ck = sys.argv[1] if len(sys.argv) > 1 else "data/planner_stageB_v5.pt"
    c = torch.load(ck, weights_only=False)
    p = Planner(c["vocab"]).to(DEV); p.load_state_dict(c["state"]); p.eval()
    items = [("fr", 0), ("fr", 4), ("en", 0), ("en", 3)]
    jobs = [{"name": f"{l}{i}", "ipa": to_ipa(TEXTS[l][i], l), "params": {}} for l, i in items]
    plans = plan(jobs)
    tracks = {}
    with torch.no_grad():
        for (l, i), j in zip(items, jobs):
            seg = seg_inputs(plans[j["name"]]["segments"], p.vocab, l)
            h, logd = p.encode(seg); d = torch.exp(logd)
            F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
            v, w = p.decode(h, seg, d, t[None], t_start=0.11)
            tracks[j["name"]] = (v, w, t)
    # 1. regression: the default path (GeomNet v1, no body) reproduces the stored example
    r1 = load_calibration(Renderer(geomnet=load_geomnet()), "data/renderer_calib_v6.pt")
    v, w, t = tracks["fr0"]
    with torch.no_grad():
        torch.manual_seed(0)
        y = Pipeline(r1)(v, w, t, torch.tensor([110.0], device=DEV))[0][0].cpu().numpy()
    ref, _ = sf.read(f"{OUT}/planner_stageB_v5/fr0.wav", dtype="float32")
    print(f"regression (no body): max |difference| to the stored example {np.abs(norm(y) - ref).max():.2e}", flush=True)
    # 2. bodies through GeomNet v2
    r2 = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_calib_v6.pt")
    pipe = Pipeline(r2)
    os.makedirs(f"{OUT}/bodies", exist_ok=True)
    for bname, (fe, ch) in BODIES.items():
        b = mix(fe, ch)
        body = {k: torch.tensor([val], device=DEV) for k, val in b.items()}
        f0 = default_f0(fe, ch)
        for name, (v, w, t) in tracks.items():
            v = v.clone(); v[..., 20] = v[..., 20] * (f0 / 110.0)   # the planner's f0 track, moved to this body's range
            with torch.no_grad():
                torch.manual_seed(0)
                y = pipe(v, w, t, torch.tensor([f0], device=DEV), body)[0][0].cpu().numpy()
            sf.write(f"{OUT}/bodies/{bname}_{name}.wav", norm(y), 24000)
        print(f"  {bname:15s} scale {b['scale']:.3f} pharynx {b['pharynx']:.3f} fold {b['fold_length']:.2f} open phase {b['open_phase']:.2f} f0 {f0:.0f} Hz", flush=True)
    au = lambda q: f'<audio controls preload="none" src="{q}"></audio>'
    heads = "".join(f"<th>{html.escape(TEXTS[l][i])}</th>" for l, i in items)
    rows = "".join(f"<tr><th>{b}</th>" + "".join(f"<td>{au(f'bodies/{b}_{l}{i}.wav')}</td>" for l, i in items) + "</tr>" for b in BODIES)
    open(f"{OUT}/bodies.html", "w").write(f"""<!doctype html><meta charset="utf-8"><title>Bodies</title>
<style>body{{font:15px system-ui,sans-serif;margin:24px}} table{{border-collapse:collapse}} td,th{{border:1px solid #d0d0d0;padding:6px}}
th{{text-align:left;font-size:13px}} audio{{width:220px}}</style>
<h1>One planner, several bodies</h1><p>Stage B planner v5 through the body-conditioned renderer (GeomNet v2, fixed airway scaled to the
body, glottal source with the body's fold length and open phase). Not recalibrated yet: the renderer's constants were fitted on the male
voice only.</p><table><thead><tr><th></th>{heads}</tr></thead><tbody>{rows}</tbody></table>""")
    print(f"wrote {OUT}/bodies.html")


if __name__ == "__main__":
    main()
