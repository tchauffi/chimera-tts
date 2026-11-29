"""Evaluate the enhancer mode (physics -> mel enhancer -> Vocos) and build its listening page.

usage: python scripts/enhance_eval.py [enhancer checkpoint]   (default data/enhancer.pt)
1. TTS v5, 40 held-out French sentences (breathy renderer, male body; z: the mean voice latent of the training
   corpus's male speakers): realism, Frechet, WER (Whisper-base) for the physics as is, the vocoder alone, the enhancer.
2. Unseen speakers, resynthesis of their recordings (their own z): realism and speaker similarity (WavLM x-vector).
3. Imitation: the TTS sentence with each unseen speaker's inferred body and pitch, enhanced with their z.
4. Control: random articulation through the physics (no speech); words Whisper finds before / after enhancement.
Domain: 1 (LibriTTS-R, clean) at inference. Writes data/examples/enhancer/*.wav and data/examples/enhancer.html.
"""
import html
import os
import sys

os.environ.setdefault("EVAL_OUT", "data/source_sweep")

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

DEV = "cuda"
OUT = "data/examples/enhancer"


def norm(y):
    return (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)


def main():
    from vocos import Vocos
    from diff_chimera.enhancer import level, load_enhancer
    from diff_chimera.geomnet import load_geomnet
    from diff_chimera.planner import Planner
    from diff_chimera.renderer import Pipeline, Renderer, load_calibration
    from eval_tts import frame_times, plan, seg_inputs
    from faster_whisper import WhisperModel
    from imitate import Imitator, SpeakerSim
    from realism_metrics import Embedder, frechet
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from train_voice_ae_real import load_multi
    from tts_baseline import sentences, to_ipa, wer
    os.makedirs(OUT, exist_ok=True); os.makedirs("data/source_sweep/dump", exist_ok=True)
    G = load_enhancer(sys.argv[1] if len(sys.argv) > 1 else "data/enhancer.pt")
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEV).eval()

    @torch.no_grad()
    def vocode(y):
        x = level(torch.tensor(y, device=DEV)[None])
        return voc.decode(voc.feature_extractor(x))[0, : len(y)].cpu().numpy()

    @torch.no_grad()
    def enhance(y, z):
        x = level(torch.tensor(y, device=DEV)[None])
        m = G(voc.feature_extractor(x), torch.as_tensor(z, device=DEV, dtype=torch.float32).reshape(1, -1), torch.tensor([1], device=DEV))
        return voc.decode(m)[0, : len(y)].cpu().numpy()

    P = np.load("data/enh/pairs.npz")
    items, _ = load_multi()
    gender = {it["speaker"]: it["gender"] for it in items}
    male_tr = [k for k in range(len(P["split"])) if P["split"][k] == "train" and gender.get(str(P["speaker"][k])) == "M"]
    z_default = P["z"][male_tr].mean(0)
    # scorers
    cache = np.load("data/realism/embeddings.npz"); R, Eng = cache["real"], cache["engine_defaults"]
    sc = StandardScaler().fit(np.vstack([R, Eng])); clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(np.vstack([R, Eng])), [1] * len(R) + [0] * len(Eng))
    pca = PCA(16, random_state=0).fit(np.vstack([R, Eng])); emb = Embedder(); asr = WhisperModel("base", device="cpu", compute_type="int8")
    realism = lambda clips: (float(clf.decision_function(sc.transform(E := emb([resample_poly(y, 2, 3).astype(np.float32) for y in clips]))).mean()), frechet(pca.transform(R), pca.transform(E)))
    transcribe = lambda y, lang="fr": " ".join(s.text for s in asr.transcribe(resample_poly(norm(y), 2, 3).astype(np.float32), language=lang, beam_size=1)[0]).strip()

    def wer_of(clips, texts):
        e = k = 0
        for y, t in zip(clips, texts):
            ee, kk = wer(t, transcribe(y)); e += ee; k += kk
        return 100 * e / k

    rows = {}
    # 1. TTS
    r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), "data/renderer_breathy.pt").to(DEV); pipe = Pipeline(r)
    texts = [it[0] for it in sentences("fr", 40)]
    jobs = [{"name": f"s{i:02d}", "ipa": to_ipa(t, "fr"), "params": {}} for i, t in enumerate(texts)]
    plans = plan(jobs)
    c = torch.load("data/planner_stageB_v5.pt", weights_only=False); p = Planner(c["vocab"]).to(DEV); p.load_state_dict(c["state"]); p.eval()
    tts = []
    with torch.no_grad():
        for i, j in enumerate(jobs):
            seg = seg_inputs(plans[j["name"]]["segments"], p.vocab)
            h, logd = p.encode(seg); d = torch.exp(logd)
            F = int(np.ceil((0.11 + d.sum().item() + 0.25) / 0.01)); t = frame_times(F)
            v, w = p.decode(h, seg, d, t[None], t_start=0.11)
            torch.manual_seed(i); tts.append(pipe(v, w, t, torch.tensor([110.0], device=DEV))[0][0].cpu().numpy())
    tts_v = [vocode(y) for y in tts]; tts_e = [enhance(y, z_default) for y in tts]
    print("1. TTS v5, 40 French sentences (male voice)", flush=True)
    for name, clips in (("physics as is", tts), ("vocoder only", tts_v), ("enhancer + vocoder", tts_e)):
        rs, fd = realism(clips)
        print(f"   {name:20s} realism {rs:+.2f}  Frechet {fd:.2f}  WER {wer_of(clips, texts):.1f}%", flush=True)
    for k in range(4):
        for tag, clips in (("asis", tts), ("enh", tts_e)):
            sf.write(f"{OUT}/tts{k}_{tag}.wav", norm(clips[k]), 24000)
    rows["tts"] = [(texts[k], f"tts{k}_asis.wav", f"tts{k}_enh.wav") for k in range(4)]
    # 2. unseen speakers: resynthesis
    un = [k for k in range(len(P["split"])) if P["split"][k] == "unseen"][::15][:32]
    ss = SpeakerSim()
    real_c, syn_c, enh_c, sims = [], [], [], []
    for k in un:
        a, b = P["off"][k], P["off"][k + 1]
        yr, ys = P["real"][a:b].astype(np.float32)[: 6 * 24000], P["synth"][a:b].astype(np.float32)[: 6 * 24000]
        ye = enhance(ys, P["z"][k])
        real_c.append(yr); syn_c.append(ys); enh_c.append(ye)
        sims.append((ss.sim(yr, ys), ss.sim(yr, ye)))
    sims = np.array(sims)
    print("2. Unseen speakers, resynthesis of their recordings", flush=True)
    for name, clips, s_ in (("real recordings", real_c, None), ("physics as is", syn_c, sims[:, 0]), ("enhancer + vocoder", enh_c, sims[:, 1])):
        rs, fd = realism(clips)
        print(f"   {name:20s} realism {rs:+.2f}  Frechet {fd:.2f}" + (f"  speaker similarity to the real voice {s_.mean():.3f}" if s_ is not None else ""), flush=True)
    for k in range(4):
        sf.write(f"{OUT}/s2s{k}_real.wav", norm(real_c[k]), 24000); sf.write(f"{OUT}/s2s{k}_asis.wav", norm(syn_c[k]), 24000); sf.write(f"{OUT}/s2s{k}_enh.wav", norm(enh_c[k]), 24000)
    rows["s2s"] = [(f"{P['speaker'][un[k]]}", f"s2s{k}_real.wav", f"s2s{k}_asis.wav", f"s2s{k}_enh.wav") for k in range(4)]
    # 3. imitation of unseen speakers
    im = Imitator("data/voice_ae_real_v4.pt")
    im.r = r; im.pipe = pipe
    spk_items = {}
    for it in items:
        if it["split"] == "unseen":
            spk_items.setdefault(it["speaker"], []).append(it)
    sent = {"fr": "Bonjour, je suis une voix synthétique, et je parle avec ce corps.", "en": "Hello, I am a synthetic voice, speaking with this body."}
    print("3. Imitation of unseen speakers (new sentence)", flush=True)
    rows["imit"] = []
    isims = []
    for k, (spk, its) in enumerate(sorted(spk_items.items())[:6]):
        y0 = its[0]["audio"][: 8 * 24000]
        zz, body, f0m, _ = im.voice(y0, 0, [x["audio"][: 8 * 24000] for x in its[1:5]])
        yt = im.speak(sent[its[0]["lang"]], its[0]["lang"], body, f0m); ye = enhance(yt, zz[0].cpu().numpy())
        isims.append((ss.sim(y0, yt), ss.sim(y0, ye)))
        sf.write(f"{OUT}/imit{k}_ref.wav", norm(y0), 24000); sf.write(f"{OUT}/imit{k}_asis.wav", norm(yt), 24000); sf.write(f"{OUT}/imit{k}_enh.wav", norm(ye), 24000)
        rows["imit"].append((f"{spk} ({its[0]['gender']}, {its[0]['lang']})", f"imit{k}_ref.wav", f"imit{k}_asis.wav", f"imit{k}_enh.wav"))
    isims = np.array(isims)
    print(f"   speaker similarity to the real voice: physics as is {isims[:, 0].mean():.3f}, enhanced {isims[:, 1].mean():.3f} "
          f"(enhanced closer for {int((isims[:, 1] > isims[:, 0]).sum())}/{len(isims)})", flush=True)
    # 4. control: random articulation, no speech
    from diff_chimera.geomnet import A_MAX, A_MIN
    lo, hi = torch.tensor(A_MIN, device=DEV), torch.tensor(A_MAX, device=DEV)
    print("4. Control: random articulation through the physics (no words)", flush=True)
    rows["ctrl"] = []
    nw = []
    with torch.no_grad():
        for k in range(8):
            g = torch.Generator(device=DEV).manual_seed(k)
            Fr = 400
            u = torch.rand(1, Fr // 25 + 2, 17, device=DEV, generator=g)
            u = torch.nn.functional.interpolate(u.transpose(1, 2), size=Fr, mode="linear", align_corners=True).transpose(1, 2)
            x = lo + (hi - lo) * (0.15 + 0.7 * u)
            st = dict(x=x, f0=torch.full((1, Fr), 115.0, device=DEV), abduction=torch.full((1, Fr), 0.01, device=DEV), gate=torch.ones(1, Fr, device=DEV))
            from diff_chimera.s2s import state_to_src
            torch.manual_seed(k); ys = r.render(r.geometry(x), state_to_src(st))[0].cpu().numpy()
            ye = enhance(ys, z_default)
            ta, te = transcribe(ys), transcribe(ye)
            nw.append((len(ta.split()), len(te.split())))
            if k < 3:
                sf.write(f"{OUT}/ctrl{k}_asis.wav", norm(ys), 24000); sf.write(f"{OUT}/ctrl{k}_enh.wav", norm(ye), 24000)
                rows["ctrl"].append((f"random articulation {k}: Whisper hears “{ta[:60]}” → “{te[:60]}”", f"ctrl{k}_asis.wav", f"ctrl{k}_enh.wav"))
    nw = np.array(nw)
    print(f"   words Whisper finds per 4 s clip: physics as is {nw[:, 0].mean():.1f}, enhanced {nw[:, 1].mean():.1f}", flush=True)
    # page
    au = lambda q: f'<audio controls preload="none" src="enhancer/{q}"></audio>'
    sec = lambda title, heads, rs_: f"<h2>{title}</h2><table><tr>{''.join(f'<th>{h}</th>' for h in heads)}</tr>" + "".join(
        "<tr><td>" + html.escape(r_[0]) + "</td>" + "".join(f"<td>{au(f)}</td>" for f in r_[1:]) + "</tr>" for r_ in rs_) + "</table>"
    page = f"""<!doctype html><meta charset="utf-8"><title>Enhancer</title>
<style>body{{font:15px system-ui,sans-serif;margin:24px;max-width:1200px}} table{{border-collapse:collapse;margin-bottom:20px}} td,th{{border:1px solid #ddd;padding:6px}}
th{{text-align:left;font-size:13px;background:#f3f4f7}} audio{{width:220px}} td:first-child{{max-width:330px;font-size:13px}}</style>
<h1>Enhancer mode: physics → mel enhancer → neural vocoder</h1>
<p>The physics decides the words, timing, pitch, body and articulation; the enhancer (trained on real recordings paired with their
resynthesis through the physics) restores spectral detail, and Vocos renders the waveform. Numbers in the console log of scripts/enhance_eval.py.</p>
{sec("Text to speech (TTS v5, male voice)", ["Sentence", "physics as is", "enhanced"], rows["tts"])}
{sec("Unseen speakers: resynthesis of their recordings", ["Speaker", "real recording", "physics as is", "enhanced"], rows["s2s"])}
{sec("Imitation of unseen speakers (new sentence)", ["Speaker", "real recording", "physics as is", "enhanced"], rows["imit"])}
{sec("Control: random articulation (no words) — the enhancer must not invent speech", ["", "physics as is", "enhanced"], rows["ctrl"])}"""
    open("data/examples/enhancer.html", "w").write(page)
    print("wrote data/examples/enhancer.html")


if __name__ == "__main__":
    main()
