"""Listening comparison of the glottal source variants (the realism metric cannot hear cycle-level variation).

usage: python scripts/naturalness_demo.py [voice AE checkpoint for the S2S rows]   (default data/voice_ae_real_v3.pt)
Rows: 3 TTS v5 sentences and 3 S2S resyntheses of unseen speakers. Columns: plain source; jitter 1% + shimmer 4% +
drift 1%; breathier (vq -0.6, or the voice quality the autoencoder learned when it has one); both.
Writes data/examples/naturalness/*.wav and data/examples/naturalness.html.
"""
import html
import os
import sys

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import soundfile as sf
import torch

from diff_chimera.geomnet import load_geomnet
from diff_chimera.planner import Planner
from diff_chimera.renderer import Pipeline, Renderer, SourceDynamics, load_calibration
from diff_chimera.s2s import MelFeatures, state_to_src
from diff_chimera.voice_ae import load_voice_ae, pitch_stats

DEV = "cuda"
OUT = "data/examples/naturalness"
VARIANTS = [("plain", (0, 0, 0), False), ("micro-variation", (0.01, 0.04, 0.01), False), ("breathier", (0, 0, 0), True), ("both", (0.01, 0.04, 0.01), True)]


def norm(y):
    return (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)


def main():
    from eval_tts import frame_times, plan, seg_inputs
    from train_voice_ae_real import crop, load_multi, tensors
    from tts_baseline import sentences, to_ipa
    ae_path = sys.argv[1] if len(sys.argv) > 1 else "data/voice_ae_real_v3.pt"
    os.makedirs(OUT, exist_ok=True); os.makedirs("data/source_sweep/dump", exist_ok=True)
    r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_calib_v7.pt").to(DEV)
    pipe = Pipeline(r)
    texts = [it[0] for it in sentences("fr", 40)][:3]
    jobs = [{"name": f"s{i:02d}", "ipa": to_ipa(t, "fr"), "params": {}} for i, t in enumerate(texts)]
    plans = plan(jobs)
    c = torch.load("data/planner_stageB_v5.pt", weights_only=False)
    p = Planner(c["vocab"]).to(DEV); p.load_state_dict(c["state"]); p.eval()
    ae = load_voice_ae(ae_path); feats = MelFeatures().to(DEV)
    items, _ = load_multi()
    un = [it for it in items if it["split"] == "unseen"][::12][:3]
    rows = []
    with torch.no_grad():
        for i, j in enumerate(jobs):
            seg = seg_inputs(plans[j["name"]]["segments"], p.vocab)
            h, logd = p.encode(seg); d = torch.exp(logd)
            F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
            v, w = p.decode(h, seg, d, t[None], t_start=0.11)
            x = r.dyn(v[..., :17], w[..., :17], torch.round(t * 750.0).long())
            sd = SourceDynamics(pipe.base_abduction, pipe.pressure, torch.tensor([[110.0]], device=DEV))
            names = ("abduction", "closure", "breath", "f0")
            src0 = sd({f"{c_}_v": v[..., 17 + k] for k, c_ in enumerate(names)} | {f"{c_}_w": w[..., 17 + k] for k, c_ in enumerate(names)})
            cells = []
            for vn, (jit, shim, dr), breathy in VARIANTS:
                r.jitter, r.shimmer, r.drift = jit, shim, dr
                src = dict(src0)
                if breathy:
                    src["vq"] = torch.full_like(src["f0"], -0.6)
                torch.manual_seed(i)
                y = r.render(r.geometry(x), src)[0].cpu().numpy()
                fn = f"tts{i}_{vn.replace(' ', '_')}.wav"; sf.write(f"{OUT}/{fn}", norm(y), 24000); cells.append(fn)
            rows.append((f"TTS v5: {texts[i]}", cells))
        rng = np.random.default_rng(0)
        for i, it in enumerate(un):
            cr = crop(it, rng, 600, False)
            aud, ssl, f0r, vm, mask, N = tensors([cr])
            st, z, body = ae(feats(aud, N), ssl, mask, pitch=pitch_stats(f0r, (vm > 0) & mask))
            st = dict(st); st["f0"] = torch.where(vm > 0, f0r, st["f0"])
            learned = "vq" in st
            cells = []
            sf.write(f"{OUT}/s2s{i}_real.wav", norm(aud[0].cpu().numpy()), 24000)
            for vn, (jit, shim, dr), breathy in VARIANTS:
                r.jitter, r.shimmer, r.drift = jit, shim, dr
                src = state_to_src(st)
                if breathy:
                    if learned:
                        src["vq"], src["asp"] = st["vq"], st["asp"]
                    else:
                        src["vq"] = torch.full_like(st["gate"], -0.6)
                torch.manual_seed(100 + i)
                y = r.render(r.geometry(st["x"], body), src)[0][: aud.shape[1]].cpu().numpy()
                fn = f"s2s{i}_{vn.replace(' ', '_')}.wav"; sf.write(f"{OUT}/{fn}", norm(y), 24000); cells.append(fn)
            rows.append((f"S2S resynthesis, unseen speaker {it['speaker']} ({it['gender']}, {it['lang']}) <audio controls preload='none' src='naturalness/s2s{i}_real.wav'></audio>", cells))
    au = lambda q: f'<audio controls preload="none" src="naturalness/{q}"></audio>'
    heads = ["plain source", "jitter 1% + shimmer 4% + drift 1%", "breathier (learned voice quality)" if "vq" in st else "breathier (vq -0.6)", "both"]
    body_rows = "".join(f"<tr><td>{lab if lab.startswith('S2S') else html.escape(lab)}</td>" + "".join(f"<td>{au(c_)}</td>" for c_ in cells) + "</tr>" for lab, cells in rows)
    open("data/examples/naturalness.html", "w").write(f"""<!doctype html><meta charset="utf-8"><title>Source naturalness</title>
<style>body{{font:15px system-ui,sans-serif;margin:24px;max-width:1300px}} table{{border-collapse:collapse}} td,th{{border:1px solid #ddd;padding:6px;vertical-align:top}}
th{{text-align:left;font-size:13px;background:#f3f4f7}} audio{{width:220px}} td:first-child{{max-width:300px;font-size:13px}}</style>
<h1>Glottal source variants</h1><p>The WavLM realism metric barely moves between these; judge by ear. S2S rows: the real recording is in the first cell.</p>
<table><thead><tr><th></th>{''.join(f'<th>{h}</th>' for h in heads)}</tr></thead><tbody>{body_rows}</tbody></table>""")
    print("wrote data/examples/naturalness.html")


if __name__ == "__main__":
    main()
