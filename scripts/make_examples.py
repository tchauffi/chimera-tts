"""Listening examples: new French and English sentences through the rule-based FDTD engine and the neural planners (torch
pipeline), and speech-to-speech resyntheses of held-out real recordings (French and English).

usage: python scripts/make_examples.py [planner checkpoints...]   (default: data/planner.pt data/planner_stageB_v5.pt)
S2S encoders: data/s2s_encoder.pt (FDTD only) and data/s2s_encoder_real_v1.pt (real-speech fine-tuned), if present.
Writes data/examples/<condition>/<name>.wav and data/examples/index.html.
"""
import html
import os
import sys

os.environ.setdefault("EVAL_OUT", "data/examples")

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from diff_chimera.geomnet import load_geomnet
from diff_chimera.planner import KINDS, Planner
from diff_chimera.renderer import Pipeline, Renderer, load_calibration
from eval_tts import frame_times, plan
from tts_baseline import to_ipa

DEV = "cuda"
OUT = os.environ["EVAL_OUT"]
PAUSE = "‖"
TEXTS = {
    "fr": ["Bonjour, je suis une voix synthétique.",
           "Le chat dort paisiblement sur le canapé du salon.",
           "Demain, il fera beau sur toute la côte atlantique.",
           "Pouvez-vous me dire où se trouve la gare, s'il vous plaît ?",
           "La physique de la voix humaine est fascinante.",
           "Salut, c'est Chimera !"],
    "en": ["Hello, I am a synthetic voice.",
           "The quick brown fox jumps over the lazy dog.",
           "Could you tell me the way to the station, please?",
           "The physics of the human voice is fascinating.",
           "It will be sunny tomorrow along the whole coast."],
}
S2S = [("data/s2s_encoder.pt", "Resynthesis: encoder trained on FDTD speech only"),
       ("data/s2s_encoder_real_v1.pt", "Resynthesis: fine-tuned on real speech")]
NAMES = {"planner": "Stage A planner (distilled, torch)", "planner_stageB_v5": "Stage B planner v5 (torch; fine-tuned on French speech)"}
norm = lambda y: (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)
au = lambda p: f'<audio controls preload="none" src="{p}"></audio>'


def seg_inputs(segs, vocab, lang):
    tok, kinds, stress, flags = [], [], [], []
    prev = segs[0]["t0"]; en = float(lang == "en")
    for i, s in enumerate(segs):
        if s["t0"] > prev + 1e-6:
            tok.append(PAUSE); kinds.append(KINDS.index("pause")); stress.append(0); flags.append([0, 1, en])
        word_final = i + 1 == len(segs) or segs[i + 1].get("word") != s.get("word")
        tok.append(s["ipa"]); kinds.append(KINDS.index(s["kind"]) if s["kind"] in KINDS else KINDS.index("?"))
        stress.append(0 if s["stress"] is None else int(s["stress"]) + 1); flags.append([float(s.get("nasal", False)), float(word_final), en])
        prev = s["t1"]
    T = lambda x, dt=torch.long: torch.tensor([x], dtype=dt, device=DEV)
    return dict(tok=T([vocab.get(t, 0) for t in tok]), kind=T(kinds), stress=T(stress), flags=T(flags, torch.float32),
                mask=torch.ones(1, len(tok), dtype=torch.bool, device=DEV), params=torch.zeros(1, 26, device=DEV))


def tts(ckpts, pipe):
    jobs = [{"name": f"{lang}{i}", "ipa": to_ipa(t, lang), "params": {}, "lang": lang} for lang, ts in TEXTS.items() for i, t in enumerate(ts)]
    plans = plan([{k: j[k] for k in ("name", "ipa", "params")} for j in jobs])
    os.makedirs(f"{OUT}/engine", exist_ok=True)
    for j in jobs:
        sf.write(f"{OUT}/engine/{j['name']}.wav", norm(resample_poly(np.fromfile(f"{OUT}/dump/{j['name']}.f32", dtype="<f4"), 1, 2)), 24000)
    dirs, cols = ["engine"], ["FDTD engine (rule planner)"]
    for ck in ckpts:
        c = torch.load(ck, weights_only=False)
        p = Planner(c["vocab"]).to(DEV); p.load_state_dict(c["state"]); p.eval()
        tag = os.path.basename(ck).replace(".pt", ""); os.makedirs(f"{OUT}/{tag}", exist_ok=True)
        for j in jobs:
            seg = seg_inputs(plans[j["name"]]["segments"], p.vocab, j["lang"])
            with torch.no_grad():
                h, logd = p.encode(seg); d = torch.exp(logd)
                F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
                v, w = p.decode(h, seg, d, t[None], t_start=0.11)
                torch.manual_seed(0)
                y = pipe(v, w, t, torch.tensor([110.0], device=DEV))[0][0].cpu().numpy()
            sf.write(f"{OUT}/{tag}/{j['name']}.wav", norm(y), 24000)
        dirs.append(tag); cols.append(NAMES.get(tag, tag))
    sections = ""
    for lang, title in (("fr", "French"), ("en", "English")):
        rows = "".join(f"<tr><td class=t>{html.escape(t)}</td>" + "".join(f"<td>{au(f'{d}/{lang}{i}.wav')}</td>" for d in dirs) + "</tr>"
                       for i, t in enumerate(TEXTS[lang]))
        sections += f"<h3>{title}</h3><table><thead><tr><th>Text</th>{''.join(f'<th>{html.escape(c)}</th>' for c in cols)}</tr></thead><tbody>{rows}</tbody></table>"
    return sections


def s2s(r):
    from diff_chimera.s2s import MelFeatures, load_s2s, resynthesize
    from train_s2s_real import crop_batch, load_real
    encs = [(p, lab) for p, lab in S2S if os.path.exists(p)]
    if not encs:
        return ""
    _, va = load_real()
    pick = [it for it in va if it["name"].startswith("mls")][:3] + [it for it in va if it["name"].startswith("libritts")][:3]
    feats = MelFeatures().to(DEV)
    os.makedirs(f"{OUT}/s2s", exist_ok=True)
    rows = ""
    for k, it in enumerate(pick):
        aud, ssl, _, _, _, N, _ = crop_batch([it], np.random.default_rng(0), max_frames=600, train=False)
        sf.write(f"{OUT}/s2s/in{k}.wav", norm(aud[0].cpu().numpy()), 24000)
        cells = f"<td>{au(f's2s/in{k}.wav')}</td>"
        for e, (p, _) in enumerate(encs):
            enc = load_s2s(p)
            with torch.no_grad():
                st = enc(feats(aud, N), ssl if enc.use_ssl else None); torch.manual_seed(0)
                y = resynthesize(r, st)[0][: aud.shape[1]].cpu().numpy()
            sf.write(f"{OUT}/s2s/out{k}_{e}.wav", norm(y), 24000); cells += f"<td>{au(f's2s/out{k}_{e}.wav')}</td>"
        lang = "French (MLS)" if it["name"].startswith("mls") else "English (LibriTTS-R)"
        rows += f"<tr><td class=t>{lang}, held out, first 6 s</td>{cells}</tr>"
    heads = ["Real recording"] + [lab for _, lab in encs]
    return f"""<h2>Speech to speech: real recording &rarr; articulators &rarr; physics &rarr; audio</h2>
<table><thead><tr><th></th>{''.join(f'<th>{h}</th>' for h in heads)}</tr></thead><tbody>{rows}</tbody></table>"""


def main():
    ckpts = sys.argv[1:] or ["data/planner.pt", "data/planner_stageB_v5.pt"]
    os.makedirs(f"{OUT}/dump", exist_ok=True)
    r = load_calibration(Renderer(geomnet=load_geomnet()), "data/renderer_calib_v6.pt"); pipe = Pipeline(r)
    body = tts(ckpts, pipe) + s2s(r)
    page = f"""<!doctype html><meta charset="utf-8"><title>diff-chimera examples</title>
<style>body{{font:15px system-ui,sans-serif;margin:24px;max-width:1250px}} table{{border-collapse:collapse;margin-bottom:24px}}
td,th{{border:1px solid #d0d0d0;padding:6px;vertical-align:middle}} th{{font-weight:600;font-size:13px;text-align:left}} td.t{{max-width:280px}}
audio{{width:230px}} p{{color:#444}}</style>
<h1>diff-chimera: listening examples</h1>
<p>New sentences (not in any training set), all through the CHIMERA physical voice (male body, base f0 110 Hz). Same text front
end (espeak IPA), same noise seed. The torch conditions use the differentiable renderer; the engine column is the original Rust
FDTD voice. Stage B was trained on French speech only: its English column shows how much carries over.</p>
<h2>Text to speech</h2>{body}"""
    open(f"{OUT}/index.html", "w").write(page)
    print(f"wrote {OUT}/index.html")


if __name__ == "__main__":
    main()
