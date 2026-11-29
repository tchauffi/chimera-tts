"""A/B listening: the engine's glottal pulse vs the breathier pulse that matches real speech's H1-H2.

usage: python scripts/breathy_demo.py
4 TTS v5 sentences and 4 S2S resyntheses of unseen speakers (voice autoencoder v4), each through renderer v7 (engine
pulse) and data/renderer_breathy.pt (open quotient +0.15, skew 0.50, closure sharpness 0.25, no extra noise).
Writes data/examples/breathy/*.wav and data/examples/breathy.html.
"""
import html
import os

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import soundfile as sf
import torch

from diff_chimera.geomnet import load_geomnet
from diff_chimera.planner import Planner
from diff_chimera.renderer import Pipeline, Renderer, load_calibration
from diff_chimera.s2s import MelFeatures, state_to_src
from diff_chimera.voice_ae import load_voice_ae, pitch_stats

DEV = "cuda"
OUT = "data/examples/breathy"
CALIBS = [("engine pulse", "data/renderer_calib_v7.pt"), ("breathy pulse (H1-H2 matched)", "data/renderer_breathy.pt")]


def norm(y):
    return (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)


def main():
    from eval_tts import frame_times, plan, seg_inputs
    from train_voice_ae_real import crop, load_multi, tensors
    from tts_baseline import sentences, to_ipa
    os.makedirs(OUT, exist_ok=True); os.makedirs("data/source_sweep/dump", exist_ok=True)
    rs = [load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), c).to(DEV) for _, c in CALIBS]
    texts = [it[0] for it in sentences("fr", 40)][4:8]
    jobs = [{"name": f"s{i:02d}", "ipa": to_ipa(t, "fr"), "params": {}} for i, t in enumerate(texts)]
    plans = plan(jobs)
    c = torch.load("data/planner_stageB_v5.pt", weights_only=False)
    p = Planner(c["vocab"]).to(DEV); p.load_state_dict(c["state"]); p.eval()
    ae = load_voice_ae("data/voice_ae_real_v4.pt"); feats = MelFeatures().to(DEV)
    items, _ = load_multi()
    un = [it for it in items if it["split"] == "unseen"][1::9][:4]
    rows = []
    with torch.no_grad():
        for i, j in enumerate(jobs):
            seg = seg_inputs(plans[j["name"]]["segments"], p.vocab)
            h, logd = p.encode(seg); d = torch.exp(logd)
            F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
            v, w = p.decode(h, seg, d, t[None], t_start=0.11)
            cells = []
            for k, r in enumerate(rs):
                torch.manual_seed(i); y = Pipeline(r)(v, w, t, torch.tensor([110.0], device=DEV))[0][0].cpu().numpy()
                fn = f"tts{i}_{k}.wav"; sf.write(f"{OUT}/{fn}", norm(y), 24000); cells.append(fn)
            rows.append((html.escape(f"TTS v5: {texts[i]}"), None, cells))
        rng = np.random.default_rng(0)
        for i, it in enumerate(un):
            aud, ssl, f0r, vm, mask, N = tensors([crop(it, rng, 600, False)])
            st, z, body = ae(feats(aud, N), ssl, mask, pitch=pitch_stats(f0r, (vm > 0) & mask))
            st = dict(st); st["f0"] = torch.where(vm > 0, f0r, st["f0"])
            sf.write(f"{OUT}/real{i}.wav", norm(aud[0].cpu().numpy()), 24000)
            cells = []
            for k, r in enumerate(rs):
                torch.manual_seed(100 + i)
                y = r.render(r.geometry(st["x"], body), state_to_src(st))[0][: aud.shape[1]].cpu().numpy()
                fn = f"s2s{i}_{k}.wav"; sf.write(f"{OUT}/{fn}", norm(y), 24000); cells.append(fn)
            rows.append((f"Resynthesis, unseen speaker {it['speaker']} ({it['gender']}, {it['lang']})", f"real{i}.wav", cells))
    au = lambda q: f'<audio controls preload="none" src="breathy/{q}"></audio>'
    body = "".join(f"<tr><td>{lab}</td><td>{au(ref) if ref else ''}</td>" + "".join(f"<td>{au(c_)}</td>" for c_ in cells) + "</tr>" for lab, ref, cells in rows)
    open("data/examples/breathy.html", "w").write(f"""<!doctype html><meta charset="utf-8"><title>Breathy pulse</title>
<style>body{{font:15px system-ui,sans-serif;margin:24px;max-width:1200px}} table{{border-collapse:collapse}} td,th{{border:1px solid #ddd;padding:6px}}
th{{text-align:left;font-size:13px;background:#f3f4f7}} audio{{width:230px}} td:first-child{{max-width:330px;font-size:13px}}</style>
<h1>Engine glottal pulse vs a breathier pulse matched to real speech</h1>
<p>The engine's pulse gives an H1-H2 about 6 dB below real speech (too pressed). The breathier pulse (open quotient +0.15, more symmetric,
softer closure, no added noise) matches it. Resynthesis of real speech: realism +0.53 -> +0.77, Frechet 1.51 -> 1.40. TTS v5: realism
-2.08 -> -1.89, WER 37.8% -> 40.7% (one seed; the planner was trained with the engine pulse).</p>
<table><thead><tr><th></th><th>real recording</th>{''.join(f'<th>{html.escape(n)}</th>' for n, _ in CALIBS)}</tr></thead><tbody>{body}</tbody></table>""")
    print("wrote data/examples/breathy.html")


if __name__ == "__main__":
    main()
