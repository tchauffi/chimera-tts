"""TTS-domain inputs for fine-tuning the enhancer: sentences spoken by the planner through the physics (no real pair).

usage: python scripts/build_tts_enh_data.py [n]   (default 2000)
Texts: gen_dataset.text_pool (French MLS chunks and English LibriTTS-R sentences, evaluation sentences excluded), 70 %
French. Planner v5, renderer with the breathy pulse, body 50 % male, 30 % female, 20 % random blends, pitch at the
body's default. Each clip keeps its text, language and a voice latent z from a training speaker of matching gender
(data/enh/pairs.npz). Writes data/enh/tts.npz.
"""
import os
import random
import sys

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import torch

DEV = "cuda"


def main():
    from diff_chimera.body import mix
    from diff_chimera.geomnet import load_geomnet
    from diff_chimera.planner import load_planner
    from diff_chimera.renderer import Pipeline, Renderer, load_calibration
    from eval_tts import frame_times
    from stageB_samples import _plan_ipa as plan
    from gen_dataset import ipa_batch, text_pool
    from make_examples import seg_inputs
    from train_voice_ae_real import load_multi
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    rng = random.Random(7); nrng = np.random.default_rng(7)
    fr, en = text_pool(rng); rng.shuffle(fr); rng.shuffle(en)
    n_fr = int(0.7 * n); texts = [("fr", t) for t in fr[:n_fr]] + [("en", t) for t in en[: n - n_fr]]
    ipas = {}
    for lang in ("fr", "en"):
        tl = [t for l, t in texts if l == lang]
        ipas.update(zip([(lang, t) for t in tl], ipa_batch(tl, lang)))
    jobs = [{"name": f"t{i}", "ipa": ipas[(l, t)], "params": {}} for i, (l, t) in enumerate(texts)]
    plans = plan(jobs)   # plan_segments only (no FDTD render)
    pipe = Pipeline(load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_breathy.pt").to(DEV))
    p = load_planner("data/planner_stageB_v5.pt").eval()
    P = np.load("data/enh/pairs.npz"); items, _ = load_multi(); gender = {it["speaker"]: it["gender"] for it in items}
    zs = {g: P["z"][[k for k in range(len(P["split"])) if P["split"][k] == "train" and gender.get(str(P["speaker"][k])) == g]] for g in ("F", "M")}
    audio, meta_t, meta_l, Z = [], [], [], []
    with torch.no_grad():
        for i, ((lang, text), j) in enumerate(zip(texts, jobs)):
            if j["name"] not in plans or not plans[j["name"]]["segments"]:
                continue
            u = nrng.random()
            fe, ch = (0.0, 0.0) if u < 0.5 else ((1.0, 0.0) if u < 0.8 else (float(nrng.random()), float(nrng.random()) * 0.5))
            w = {"male": (1 - ch) * (1 - fe), "female": (1 - ch) * fe, "child": ch}
            f0 = 110 * w["male"] + 200 * w["female"] + 250 * w["child"]
            body = {k: torch.tensor([v], device=DEV) for k, v in mix(fe, ch).items()}
            seg = seg_inputs(plans[j["name"]]["segments"], p.vocab, lang)
            h, logd = p.encode(seg); d = torch.exp(logd)
            F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01))
            if F > 1200:
                continue
            t = frame_times(F); v, w_ = p.decode(h, seg, d, t[None], t_start=0.11)
            v = v.clone(); v[..., 20] = v[..., 20] * (f0 / 110.0)
            torch.manual_seed(i); y = pipe(v, w_, t, torch.tensor([f0], device=DEV), body)[0][0]
            if not torch.isfinite(y).all():
                continue
            audio.append(y.cpu().numpy().astype(np.float16)); meta_t.append(text); meta_l.append(lang)
            pool = zs["F"] if fe >= 0.5 or ch >= 0.5 else zs["M"]
            Z.append(pool[int(nrng.integers(len(pool)))])
            if i % 500 == 0:
                print(f"  {i}/{len(texts)}", flush=True)
    off = np.cumsum([0] + [len(a) for a in audio])
    np.savez("data/enh/tts.npz", audio=np.concatenate(audio), off=off, text=np.array(meta_t), lang=np.array(meta_l), z=np.stack(Z))
    print(f"{len(audio)} TTS clips, {off[-1] / 24000 / 3600:.2f} h -> data/enh/tts.npz")


if __name__ == "__main__":
    main()
