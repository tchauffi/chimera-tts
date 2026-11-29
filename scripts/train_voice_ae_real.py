"""Voice autoencoder, stage 2: real multi-speaker speech by analysis-by-synthesis through the body-conditioned physics.

usage: python scripts/train_voice_ae_real.py [steps] [tag] [weights, e.g. mel=1,ssl=1,asr=0.5,...]
Data: data/s2s/ssl_multi.npz (MLS French dev+test and LibriTTS-R dev+test-clean speakers, with transcripts) and
data/s2s/f0_multi.npz (pYIN). Ten speakers are held out entirely (unseen voices); 5% of the others' files are held out.
Crops are cut at word boundaries (forced alignment, data/align_multi.json) and carry their own transcript for the
Whisper loss. Each training item is a crop of one recording plus a *different* recording of the same speaker as the voice reference:
the voice latent z comes from the reference, so it can only carry who is speaking, not what is said.
  state, z, body = AE(crop | voice from reference) -> resynthesize (GeomNet v2, scaled airway, body source) -> audio
Losses:
  mel      log-mel L1, RMS-normalised, shared floor 50 dB below the input's peak
  ssl      WavLM layer-6 feature matching (layer-normalised L1)
  asr      Whisper-small teacher-forced NLL of the transcript (language per item)
  f0       log f0 against pYIN on voiced frames (resynthesis uses the pYIN f0 there, and the predicted f0, detached,
           elsewhere: the reconstruction losses do not train the pitch head)
The voice encoder gets the reference's pitch statistics (pYIN); half the encoder inputs are low-passed at 8 kHz (MLS is
16 kHz audio, LibriTTS-R 24 kHz: the bandwidth must not read as a body cue). Stage 1 model: STAGE1 (env).
  anchor   L1 to the frozen stage-1 model's state (articulators, log f0, abduction, gate) on the same input and voice
  body     L1 between the inferred body and the stage-1 model's for the same reference (stage 1 learned anatomy from
           true bodies; without it the body drifts to the middle and speaker differences go into the articulation)
  smooth   second differences of the articulators
  consist  z of the crop itself vs z of the reference (one speaker, one voice)
  prior    adversarial autoencoder critic (z vs N(0, I))
  vqt      voice-quality targets: per-frame H1-H2 and H1-H4 (dB) of the resynthesis vs the real recording, voiced frames
  adv, fm  multi-period waveform discriminator (voice_quality.MPD): hinge, and feature matching against the paired real
           recording (both level-normalised); with LEARN_SOURCE=1 the renderer's global source settings train too
           (spectral tilt, aspiration shape and level, pulse skew and closure sharpness offsets)
  sv       speaker identity: 1 - cosine of ECAPA-TDNN embeddings (speechbrain/spkrec-ecapa-voxceleb, frozen) of the
           physics resynthesis and of the reference crop (another recording of the speaker); the enhancer is not in this
           loop, so identity has to come from the physics. Validation adds WavLM-SV (a different model) on the unseen
           speakers: own-speaker similarity, margin over the other speakers' references, nearest-reference ID.
  vsrc     (env VSRC=1) the voice map also sets the voice's own source (voice_ae.VSRC_KEYS: glottal pulse skew, closure
           sharpness, open quotient, source tilt and high shelf, aspiration level and tilt, frication level and tilt);
           loss: mean squared knob / its range (a pull toward the renderer's global setting). Logged: at_bound, the share
           of knobs past 90 % of their range (a knob pinned at its limit is being abused). EXTRA=3 adds a per-frame log
           lung pressure (press) to vq and asp; the vq term regularises it too.
  Anti-shortcut regularisers (the physics must explain the voice, not tricks of it):
  cpp      noise guard: cepstral peak prominence of the resynthesis more than 1 dB below the real recording's on voiced
           frames (aspiration / frication noise must not fill the spectrum); env CPP_SIDES=both also bounds a buzzier
           voice, CPP_DEAD the dead zone (dB, 1.0); cpp_diff logs the signed gap
  edge     time spent in the outer 5 % of any articulator's range (impossible tract shapes)
  the vsrc term adds a strong hinge past 80 % of each knob's range, the vq term hinges vq past 0.9 and press past 0.6;
  the sv embeddings see independently channel-augmented audio (random EQ slope +-6 dB/octave, gain, white noise at
  20-35 dB SNR) on both sides, so copying the recording's channel does not pay.
  kl       (env VAE=1) the voice latent is a VAE: z ~ N(mu, sigma) of the reference while training (the mean at
           validation), KL to N(0, I) with free bits (env FREE, nats per dimension, default 0.25); use with prior=0.
           The speaker loss (spk) acts on the mean.
Env: LR (2e-5), ACC (2), VAL_EVERY (250). Writes data/voice_ae_real_<tag>.pt (best), _last.pt, samples in
data/voice_ae_samples/<tag>/.
"""
import copy
import hashlib
import html
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.utils.checkpoint
import torchaudio

from diff_chimera.geomnet import load_geomnet
from diff_chimera.renderer import Renderer, load_calibration
from diff_chimera.s2s import MelFeatures, ssl_to_frames
from diff_chimera.voice_quality import MPD, d_loss, g_losses, harmonic_measures
from diff_chimera.voice_ae import VOICE_KEYS, VSRC_KEYS, VSRC_RANGE, ZCritic, kl_free_bits, load_voice_ae, lowpass, pitch_stats, resynthesize, voice_norm
from train_s2s_real import WavLMFeat
from train_stageB import WhisperLoss

DEV = "cuda"
W = dict(cpp=0.0, edge=0.0, vsrc=0.0, sv=0.0, kl=0.0, mel=1.0, ssl=1.0, asr=0.5, f0=2.0, anchor=0.3, body=1.0, smooth=0.1, consist=0.1, prior=0.05, vq=0.02, vqt=0.0, adv=0.0, fm=0.0, spk=0.0)
BS = 2
LR = float(os.environ.get("LR", "1e-5"))
ACC = int(os.environ.get("ACC", "2"))
VAL_EVERY = int(os.environ.get("VAL_EVERY", "250"))
CALIB = "data/renderer_calib_v7.pt" if os.path.exists("data/renderer_calib_v7.pt") else "data/renderer_calib_v6.pt"
HELD_OUT_SPEAKERS = 10
STAGE1 = os.environ.get("STAGE1", "data/voice_ae_v3.pt")
EXTRA = int(os.environ.get("EXTRA", "0"))   # 2: learn per-frame voice quality and aspiration (renderer.source vq, asp)
LEARN_SOURCE = os.environ.get("LEARN_SOURCE") == "1"   # train the renderer's global source settings on real speech
VAE = os.environ.get("VAE") == "1"
VSRC = os.environ.get("VSRC") == "1"
SING_FRAC = float(os.environ.get("SING_FRAC", "0"))
CPP_SIDES = os.environ.get("CPP_SIDES", "noise")   # cpp guard: "noise" (only noisier than real) or "both" (also buzzier)
CPP_DEAD = float(os.environ.get("CPP_DEAD", "1.0"))  # its dead zone (dB)
FREE = float(os.environ.get("FREE", "0.25"))
SOURCE_PARAMS = ("src_tilt", "asp_shape", "log_asp", "skew_b", "sharp_b")


SETS = os.environ.get("SETS", "multi").split(",")        # data/s2s/ssl_<set>.npz, f0_<set>.npz, align_<set>.json


def load_multi(sets=None):
    items = []
    for name in (sets or SETS):
        items += _load_set(name)
    by_spk = {}
    for it in items:
        by_spk.setdefault((it["speaker"], it["split"] == "train"), []).append(it)
    return items, by_spk


def _load_set(set_name):
    import json
    import os
    z = np.load(f"data/s2s/ssl_{set_name}.npz"); f = np.load(f"data/s2s/f0_{set_name}.npz")
    ali = json.load(open(f"data/align_{set_name}.json")) if os.path.exists(f"data/align_{set_name}.json") else {}
    names, audio, a_off, feats, s_off = z["names"], z["audio"], z["audio_off"], z["feats"], z["off"]
    spk, lang, gender, text = z["speaker"], z["lang"], z["gender"], z["text"]
    F0, VP, f_off = f["f0"], f["vprob"], f["off"]
    speakers = sorted(set(spk.tolist()))
    # speakers without a gender label (LibriTTS-R): from their median pitch (reporting only)
    med = {}
    for k in range(len(names)):
        ff = F0[f_off[k]:f_off[k + 1]]
        med.setdefault(str(spk[k]), []).append(np.nanmedian(ff) if np.isfinite(ff).any() else np.nan)
    med = {s_: np.nanmedian(v) for s_, v in med.items()}
    gender = np.array([g if g in ("F", "M") else ("F" if med[str(s_)] > 165 else "M") for g, s_ in zip(gender.tolist(), spk.tolist())])
    rng = np.random.default_rng(0)
    if set_name == "multi":  # the original 10 held-out speakers
        unseen = set(rng.choice(speakers, HELD_OUT_SPEAKERS, replace=False).tolist())
    else:  # 8 French and 4 EARS speakers of the new set held out
        fr = sorted(s_ for s_ in speakers if s_.startswith("mlst_")); ea = sorted(s_ for s_ in speakers if s_.startswith("ears_"))
        lt = sorted(s_ for s_ in speakers if s_.startswith("lttr_"))  # and 8 LibriTTS-R train-clean-100 ones (set lttr)
        unseen = set(fr[::max(1, len(fr) // 8)][:8]) | set(ea[::max(1, len(ea) // 4)][:4]) | set(lt[::max(1, len(lt) // 8)][:8])
        vs = sorted(s_ for s_ in speakers if s_.startswith("vs_"))  # VocalSet: one female and one male singer held out
        unseen |= set([x for x in vs if x.startswith("vs_f")][:1] + [x for x in vs if x.startswith("vs_m")][:1])
    items = []
    for k in range(len(names)):
        au = audio[a_off[k]:a_off[k + 1]].astype(np.float32); n = len(au) // 240
        nm = str(names[k])
        held = int(hashlib.md5(nm.encode()).hexdigest(), 16) % 100 < 5
        split = "unseen" if str(spk[k]) in unseen else ("val" if held else "train")
        words = [(w["token"], w["start"], w["end"]) for w in ali.get(nm, {}).get("words", [])]
        items.append(dict(name=nm, speaker=str(spk[k]), lang=str(lang[k]), gender=str(gender[k]), text=str(text[k]), split=split, words=words,
                          audio=au[: n * 240], ssl=feats[s_off[k]:s_off[k + 1]], f0=F0[f_off[k]:f_off[k + 1]][:n], vprob=VP[f_off[k]:f_off[k + 1]][:n]))
    return items


def crop(it, rng, max_frames, train=True):
    """A span of whole words (with 50 ms margins) no longer than max_frames -> (item, first row, rows, transcript)."""
    F = len(it["f0"]); W_ = it["words"]
    if not W_:  # no word alignment (e.g. EARS spontaneous speech): a random crop, no transcript
        n = min(F, int(rng.integers(150, max_frames + 1)) if train else max_frames)
        r0 = int(rng.integers(0, F - n + 1)) if train else 0
        return it, r0, n, ""
    starts = list(range(len(W_))) if train else [0]
    for _ in range(20):
        i = starts[int(rng.integers(len(starts)))] if train else 0
        j = i
        while j + 1 < len(W_) and (W_[j + 1][2] - W_[i][1] + 0.1) * 100 <= max_frames:
            j += 1
        if train and j > i:
            j = int(rng.integers(i, j + 1))
        r0 = max(0, int(W_[i][1] * 100) - 5); r1 = min(F, int(np.ceil(W_[j][2] * 100)) + 5)
        if r1 - r0 >= 80 or not train:
            break
    r1 = min(r1, r0 + max_frames)
    return it, r0, r1 - r0, " ".join(w[0] for w in W_[i:j + 1])


def tensors(crops):
    N = max(c[2] for c in crops); B = len(crops)
    aud = torch.zeros(B, N * 240); ssl = torch.zeros(B, N, 768); f0 = torch.full((B, N), 100.0); vm = torch.zeros(B, N); mask = torch.zeros(B, N, dtype=torch.bool)
    for b, (it, r0, n, *_) in enumerate(crops):
        aud[b, : n * 240] = torch.tensor(it["audio"][r0 * 240:(r0 + n) * 240])
        ssl[b, :n] = ssl_to_frames(torch.tensor(it["ssl"].astype(np.float32))[None], r0 + n)[0, r0:r0 + n]
        ff = it["f0"][r0:r0 + n]; v = (~np.isnan(ff)) & (it["vprob"][r0:r0 + n] > 0.5)
        f0[b, :n] = torch.tensor(np.nan_to_num(ff, nan=100.0)); vm[b, :n] = torch.tensor(v.astype(np.float32)); mask[b, :n] = True
    return aud.to(DEV), ssl.to(DEV), f0.to(DEV), vm.to(DEV), mask.to(DEV), N


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    tag = sys.argv[2] if len(sys.argv) > 2 else "v1"
    if len(sys.argv) > 3:
        for kv in sys.argv[3].split(","):
            k, v = kv.split("="); W[k] = float(v)
    print("loss weights:", W, f"lr {LR}, batch {BS} x {ACC}, renderer {CALIB}", flush=True)
    items, by_spk = load_multi()
    tr = [it for it in items if it["split"] == "train"]
    train_spk = sorted({it["speaker"] for it in tr})
    va = [it for it in items if it["split"] == "val"][::6][:16]; un = [it for it in items if it["split"] == "unseen"][::10][:16]
    print(f"{len(tr)} train recordings, {len({it['speaker'] for it in tr})} speakers; val {len(va)}, unseen-speaker val {len(un)}", flush=True)
    ae = load_voice_ae(STAGE1, n_extra=EXTRA or None, vae=VAE or None, vsrc=VSRC or None); ae.train()
    BKEYS = list(VOICE_KEYS) + (VSRC_KEYS if ae.vsrc else [])
    anchor = copy.deepcopy(ae).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    critic = ZCritic(ae.z_dim).to(DEV)
    r = load_calibration(Renderer(geomnet=load_geomnet("data/geomnet_body.pt")), CALIB).to(DEV)
    for n_, p in r.named_parameters():
        p.requires_grad_(LEARN_SOURCE and n_ in SOURCE_PARAMS)
    src_params = [p for n_, p in r.named_parameters() if n_ in SOURCE_PARAMS and p.requires_grad]
    D = MPD().to(DEV) if (W["adv"] > 0 or W["fm"] > 0) else None
    feats = MelFeatures().to(DEV)
    melspec = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=240, n_mels=80, f_min=40, f_max=12000, power=1.0).to(DEV)
    rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt() + 1e-9
    wl = WavLMFeat(); asr = WhisperLoss().to(DEV)
    ecapa = None
    if W["sv"] > 0:
        from speechbrain.inference.speaker import EncoderClassifier
        ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=os.path.expanduser("~/.cache/speechbrain/ecapa"),
                                               run_opts={"device": "cuda:0"})
        ecapa.mods.eval()
        for p_ in ecapa.mods.parameters():
            p_.requires_grad_(False)
    from transformers import WavLMForXVector
    sv_eval = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(DEV).eval()
    lvl = lambda x: x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6) * 0.1

    def channel_aug(y16):
        """random channel: EQ slope (dB/octave around 1 kHz), gain, white noise at 20-35 dB SNR (16 kHz audio [B, S])"""
        B_, S_ = y16.shape
        Y = torch.fft.rfft(y16, dim=-1)
        f = torch.fft.rfftfreq(S_, 1 / 16000).to(y16.device).clamp_min(50.0)
        slope = (torch.rand(B_, 1, device=y16.device) * 2 - 1) * 6.0
        y = torch.fft.irfft(Y * torch.pow(10.0, slope * torch.log2(f / 1000.0)[None] / 20.0), n=S_, dim=-1)
        y = lvl(y) * torch.exp((torch.rand(B_, 1, device=y16.device) - 0.5))
        snr = 20 + 15 * torch.rand(B_, 1, device=y16.device)
        return y + torch.randn_like(y) * y.pow(2).mean(-1, keepdim=True).sqrt() * torch.pow(10.0, -snr / 20)

    stft_win = torch.hann_window(1024, device=DEV)

    def cpp(y, n):
        """cepstral peak prominence per 10 ms frame (dB) of 24 kHz audio [B, S] -> [B, n]: the peak of the real cepstrum
        in 60-400 Hz quefrencies (soft maximum) above the mean of that range"""
        S = torch.stft(y, 1024, 240, window=stft_win, center=True, return_complex=True).abs()[..., 1:n + 1] + 1e-6   # [B, 513, n]
        C = torch.fft.irfft(torch.log(S), dim=1)                                                               # [B, 1024, n]
        lo, hi = 24000 // 400, 24000 // 60
        Cd = 20 * torch.log10(C[:, lo:hi].abs() + 1e-6)
        peak = (torch.softmax(Cd * 2.0, 1) * Cd).sum(1)
        return peak - Cd.mean(1)

    def xvec(y16):
        """WavLM-SV embeddings of 16 kHz audio [B, S] (validation only)"""
        with torch.no_grad():
            x = (y16 - y16.mean(-1, keepdim=True)) / (y16.std(-1, keepdim=True) + 1e-7)
            return torch.nn.functional.normalize(sv_eval(input_values=x).embeddings, dim=-1)
    to16 = torchaudio.transforms.Resample(24000, 16000).to(DEV)
    lnorm = lambda h: torch.nn.functional.layer_norm(h, h.shape[-1:])
    span = ae.frame.hi - ae.frame.lo
    out_dir = f"data/voice_ae_samples/{tag}"; os.makedirs(out_dir, exist_ok=True)

    def ref_for(it, rng, train=True):
        pool = [x for x in by_spk.get((it["speaker"], it["split"] == "train"), []) if x["name"] != it["name"]] or [it]
        return crop(pool[int(rng.integers(len(pool)))], rng, 400, train)

    def run(crops, refs, train=True, rng=None):
        aud, ssl, f0r, vm, mask, N = tensors(crops)
        raud, rssl, rf0, rvm, rmask, rN = tensors(refs)
        a_in, r_in = aud, raud
        if train:  # half the encoder inputs band-limited to 8 kHz (the target stays the original)
            a_in = torch.where(torch.tensor(rng.random(len(crops)) < 0.5, device=DEV)[:, None], lowpass(aud), aud)
            r_in = torch.where(torch.tensor(rng.random(len(refs)) < 0.5, device=DEV)[:, None], lowpass(raud), raud)
        mel_in, rmel = feats(a_in, N), feats(r_in, rN)
        p_ref, p_self = pitch_stats(rf0, (rvm > 0) & rmask), pitch_stats(f0r, (vm > 0) & mask)
        mu_ref, lv_ref = ae.encode_dist(rmel, rssl, rmask, p_ref)
        z_ref = mu_ref + torch.randn_like(mu_ref) * (0.5 * lv_ref).exp() if (lv_ref is not None and train) else mu_ref
        st, z, body = ae(mel_in, ssl, mask, z=z_ref)
        z_self = ae.spk(mel_in, ssl, mask, p_self)
        with torch.no_grad():
            za, ba = anchor.encode_voice(rmel, rssl, rmask, p_ref)
            sa, _, _ = anchor(mel_in, ssl, mask, z=za)
        f0_used = torch.where(vm > 0, f0r, st["f0"].detach())           # measured pitch where voiced
        ekeys = [k for k in ("vq", "asp", "press") if k in st]
        args = (st["x"], f0_used, st["abduction"], st["gate"]) + tuple(body[k] for k in BKEYS) + tuple(st[k] for k in ekeys)

        def synth(x, f0, abd, gate, *rest):
            bv, ex = rest[: len(BKEYS)], rest[len(BKEYS):]
            stx = dict(x=x, f0=f0, abduction=abd, gate=gate)
            stx.update(zip(ekeys, ex))
            return resynthesize(r, stx, dict(zip(BKEYS, bv)))
        y = torch.utils.checkpoint.checkpoint(synth, *args, use_reentrant=False) if train else synth(*args)
        y = y[:, : aud.shape[1]]
        m = mask.float(); den = m.sum()
        Mg, Mr = melspec(y / rms(y)), melspec(aud / rms(aud))
        floor = Mr.amax(dim=(1, 2), keepdim=True) * 10 ** (-50 / 20)
        L = dict(mel=(torch.log(Mg + floor) - torch.log(Mr + floor)).abs().mean())
        if lv_ref is not None:
            L["kl"], kl_raw = kl_free_bits(mu_ref, lv_ref, FREE)
            L["kl_nats"] = kl_raw.mean().detach(); L["sigma"] = (0.5 * lv_ref).exp().mean().detach()
        else:
            L["kl"] = torch.zeros((), device=DEV)
        L["ssl"] = ((lnorm(wl(y, N)) - lnorm(ssl)).abs().mean(-1) * m).sum() / den
        langs = {c[0]["lang"] for c in crops}
        if W["asr"] > 0 and len(langs) == 1 and all(c[3] for c in crops):
            asr.tok.set_prefix_tokens(language="french" if langs == {"fr"} else "english", task="transcribe", predict_timestamps=False)
            y16 = to16(y)
            L["asr"] = asr(y16 / (y16.abs().amax(1, keepdim=True) + 1e-6) * 0.5, [c[3] for c in crops])
        else:
            L["asr"] = torch.zeros((), device=DEV)
        L["f0"] = ((torch.log(st["f0"]) - torch.log(f0r)).abs() * vm * m).sum() / (vm * m).sum().clamp_min(1)
        L["anchor"] = ((((st["x"] - sa["x"]) / span).abs().mean(-1) + 2 * (st["abduction"] - sa["abduction"]).abs() + (st["gate"] - sa["gate"]).abs()
                        + (torch.log(st["f0"]) - torch.log(sa["f0"])).abs()) * m).sum() / den
        L["body"] = (voice_norm(body) - voice_norm(ba)).abs().mean()
        if ae.vsrc:
            u = torch.stack([body[k] / VSRC_RANGE[k] for k in VSRC_KEYS], -1)
            L["vsrc"] = (u ** 2).mean() + 10.0 * (torch.relu(u.abs() - 0.8) ** 2).mean(); L["at_bound"] = (u.abs() > 0.9).float().mean().detach()
        else:
            L["vsrc"] = torch.zeros((), device=DEV)
        if W["cpp"] > 0 or not train:   # harmonicity guard on voiced frames
            nn_ = min(N, y.shape[1] // 240)
            cg, cr = cpp(y[:, : nn_ * 240], nn_), cpp(aud[:, : nn_ * 240], nn_)
            vv = (vm * m)[:, :nn_]
            # one-sided: only a resynthesis noisier than the real recording is penalised (noise faking the spectrum); a
            # two-sided guard forced breathiness and cost reconstruction and identity (knobs_sv, 2026-11-28)
            gap_ = (cr - cg) if CPP_SIDES == "noise" else (cg - cr).abs()     # Env CPP_SIDES: noise (default) or both
            L["cpp"] = (torch.relu(gap_ - CPP_DEAD) * vv).sum() / vv.sum().clamp_min(1)
            L["cpp_diff"] = ((cg - cr) * vv).sum().detach() / vv.sum().clamp_min(1)      # + buzzier, - noisier than real
        else:
            L["cpp"] = torch.zeros((), device=DEV)
        ux = (st["x"] - ae.frame.lo) / span
        L["edge"] = ((torch.relu((2 * ux - 1).abs() - 0.9)).mean(-1) * m).sum() / den
        d2 = (st["x"][:, 2:] - 2 * st["x"][:, 1:-1] + st["x"][:, :-2]) / span
        L["smooth"] = (d2.abs().mean(-1) * m[:, 2:]).sum() / den
        L["consist"] = (z_self - z_ref).abs().mean()
        if W["vqt"] > 0 or not train:
            hg, hr = harmonic_measures(y, f0r, N), harmonic_measures(aud, f0r, N)
            both = vm * m * (st["gate"].detach() > 0.5).float()
            L["vqt"] = (((hg["H1H2"] - hr["H1H2"]).abs() + 0.5 * (hg["H1H4"] - hr["H1H4"]).abs()) * both).sum() / both.sum().clamp_min(1) / 10.0
        else:
            L["vqt"] = torch.zeros((), device=DEV)
        if ecapa is not None:
            e_y = ecapa.encode_batch(channel_aug(to16(y)) if train else lvl(to16(y)))[:, 0]
            with torch.no_grad():
                e_r = ecapa.encode_batch(channel_aug(to16(raud)) if train else lvl(to16(raud)))[:, 0]
            L["sv"] = (1 - torch.nn.functional.cosine_similarity(e_y, e_r, dim=-1)).mean()
        else:
            L["sv"] = torch.zeros((), device=DEV)
        L["_y"], L["_aud"], L["_ref"] = y, aud, raud
        if "vq" in st:  # mild pull to the modal voice, and smooth over time
            L["vq"] = ((st["vq"] ** 2 + 0.25 * st["asp"] ** 2) * m).sum() / den + ((st["vq"][:, 1:] - st["vq"][:, :-1]).abs() * m[:, 1:]).sum() / den
            if "press" in st:
                L["vq"] = L["vq"] + ((0.5 * st["press"] ** 2) * m).sum() / den + ((st["press"][:, 1:] - st["press"][:, :-1]).abs() * m[:, 1:]).sum() / den
                L["vq"] = L["vq"] + 10.0 * (((torch.relu(st["press"].abs() - 0.6) ** 2) + torch.relu(st["vq"].abs() - 0.9) ** 2) * m).sum() / den
        else:
            L["vq"] = torch.zeros((), device=DEV)
        return L, y, z_ref, body

    def evaluate(pool, label=None):
        ae.eval(); acc = {}; bodies = {}; ey, er, who = [], [], []
        rng = np.random.default_rng(0)
        with torch.no_grad():
            for i, it in enumerate(pool):
                torch.manual_seed(0)
                c = crop(it, rng, 600, False)
                L, y, z, body = run([c], [ref_for(it, rng, False)], train=False)
                L.pop("_y"); L.pop("_aud"); ref_ = L.pop("_ref")
                ey.append(xvec(to16(y))[0]); er.append(xvec(to16(ref_))[0]); who.append(it["speaker"])
                for k in ("mel", "ssl", "asr", "f0", "vqt", "cpp_diff", "edge") + (("kl_nats",) if "kl_nats" in L else ()) + (("at_bound",) if "at_bound" in L else ()):
                    acc.setdefault(k, []).append(L[k].item())
                bodies.setdefault(it["gender"], []).append([body[k].item() for k in ("scale", "fold_length", "open_phase")])
                if label and i < 4:
                    sf.write(f"{out_dir}/{label}_{i}.wav", (y[0] / (y[0].abs().max() + 1e-9) * 0.6).float().cpu().numpy(), 24000)
                    ip = f"{out_dir}/input_{i}.wav"
                    if not os.path.exists(ip):
                        a = it["audio"][c[1] * 240:(c[1] + c[2]) * 240]; sf.write(ip, (a / (np.abs(a).max() + 1e-9) * 0.6).astype(np.float32), 24000)
        ae.train()
        out = {k: float(np.mean(v)) for k, v in acc.items()}
        S_ = (torch.stack(ey) @ torch.stack(er).t()).cpu().numpy(); same = np.array([[a == b for b in who] for a in who])
        out["sv_own"] = float(S_[same].mean())
        out["sv_margin"] = float(np.mean([S_[i][same[i]].mean() - S_[i][~same[i]].mean() for i in range(len(who)) if (~same[i]).any()]))
        out["sv_id"] = float(np.mean([same[i][int(np.argmax(S_[i]))] for i in range(len(who))]))
        bstr = " | ".join(f"{g}: scale {np.mean([b[0] for b in v]):.3f} fold {np.mean([b[1] for b in v]):.2f} open {np.mean([b[2] for b in v]):.3f}" for g, v in sorted(bodies.items()))
        return out, bstr

    def page():
        labels = sorted({f.rsplit("_", 1)[0] for f in os.listdir(out_dir) if f.endswith(".wav")}, key=lambda s: (s != "input", s))
        au = lambda q: f'<audio controls preload="none" src="{q}"></audio>' if os.path.exists(f"{out_dir}/{q}") else ""
        rows = "".join(f"<tr><th>{html.escape(lb)}</th>" + "".join(f"<td>{au(f'{lb}_{i}.wav')}</td>" for i in range(4)) + "</tr>" for lb in labels)
        heads = "".join(f"<th>{html.escape(it['speaker'])} ({it['gender']}, {it['lang']}, unseen)</th>" for it in un[:4])
        open(f"{out_dir}/index.html", "w").write(f"""<!doctype html><meta charset="utf-8"><title>Voice AE</title><style>body{{font:14px system-ui;margin:20px}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:4px}} audio{{width:220px}}</style><h3>Unseen speakers: input (top) and
resynthesis through the physics with the voice inferred from another recording of the same speaker</h3>
<table><thead><tr><th></th>{heads}</tr></thead><tbody>{rows}</tbody></table>""")

    lv_params = list(ae.spk.lv.parameters()) if ae.vae else []   # the VAE's log-variance head learns fast (it starts untrained)
    groups = [{"params": [p for p in ae.parameters() if all(p is not q for q in lv_params)], "lr": LR}]
    if lv_params:
        groups.append({"params": lv_params, "lr": 1e-3, "weight_decay": 0.0})
    if src_params:
        groups.append({"params": src_params, "lr": 1e-3, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=LR, weight_decay=1e-4)
    optD = torch.optim.AdamW(D.parameters(), lr=1e-4, betas=(0.8, 0.99)) if D is not None else None
    optC = torch.optim.AdamW(critic.parameters(), lr=1e-4, betas=(0.5, 0.9))
    rng = np.random.default_rng(1); t0 = time.time(); best = float("inf"); skipped = 0
    for step in range(steps):
        if step % VAL_EVERY == 0 or step == steps - 1:
            ev, bstr = evaluate(va); evu, bstru = evaluate(un, f"step{step:04d}"); page()
            print(f"  [val] " + " ".join(f"{k} {v:.3f}" for k, v in ev.items()) + f" || {bstr}", flush=True)
            print(f"  [unseen] " + " ".join(f"{k} {v:.3f}" for k, v in evu.items()) + f" || {bstru} ({time.time() - t0:.0f}s)", flush=True)
            torch.save(dict(state=ae.state_dict(), z_dim=ae.z_dim, n_pitch=ae.n_pitch, n_extra=ae.n_extra, vae=ae.vae, vsrc=ae.vsrc, step=step), f"data/voice_ae_real_{tag}_last.pt")
            score = evu["mel"] + evu["ssl"] + 0.3 * evu["asr"]
            if score < best:
                best = score
                torch.save(dict(state=ae.state_dict(), z_dim=ae.z_dim, n_pitch=ae.n_pitch, n_extra=ae.n_extra, vae=ae.vae, vsrc=ae.vsrc, step=step, val=ev, unseen=evu), f"data/voice_ae_real_{tag}.pt")
                if src_params:  # the renderer with its source trained on real speech (load_calibration format)
                    torch.save({n_: p.detach().cpu() for n_, p in r.named_parameters() if not n_.startswith(("dyn.", "geomnet.", "vowel."))}, f"data/renderer_real_{tag}.pt")
                print(f"  saved data/voice_ae_real_{tag}.pt (unseen mel + ssl + 0.3 asr {score:.3f})", flush=True)
        opt.zero_grad()
        for _ in range(ACC):
            u_ = rng.random()   # Env SING_FRAC: share of singing batches (VocalSet, lang "sing"); the rest French / English
            lang = "sing" if u_ < SING_FRAC else ("fr" if rng.random() < 0.5 else "en")
            pool = [it for it in tr if it["lang"] == lang] or tr
            its = [pool[i] for i in rng.choice(len(pool), BS, replace=False)]
            crops = [crop(it, rng, 300) for it in its]; refs = [ref_for(it, rng) for it in its]
            L, _, z, _ = run(crops, refs, rng=rng)
            y_, a_ = L.pop("_y"), L.pop("_aud"); L.pop("_ref")
            if D is not None:  # waveform discriminator on level-normalised audio
                nrm = lambda x: x / (x.pow(2).mean(1, keepdim=True).sqrt() + 1e-6) * 0.1
                ld = d_loss(D, nrm(a_), nrm(y_))
                optD.zero_grad(); ld.backward(); optD.step()
                L["adv"], L["fm"] = g_losses(D, nrm(a_), nrm(y_))
            else:
                L["adv"] = L["fm"] = torch.zeros((), device=DEV)
            if not all(torch.isfinite(v) for v in L.values()):
                skipped += 1; print(f"  step {step}: non-finite loss {[k for k, v in L.items() if not torch.isfinite(v)]}, skipped", flush=True); continue
            lc = torch.relu(1 - critic(torch.randn_like(z))).mean() + torch.relu(1 + critic(z.detach())).mean()
            optC.zero_grad(); lc.backward(); optC.step()
            L["prior"] = -critic(z).mean()
            (sum(W[k] * L[k] for k in W if k in L) / ACC).backward()
        gn = torch.nn.utils.clip_grad_norm_(list(ae.parameters()) + src_params, 1.0)
        if not torch.isfinite(gn):
            skipped += 1; opt.zero_grad(); print(f"  step {step}: non-finite gradient, skipped ({skipped})", flush=True); continue
        if W["spk"] > 0:  # speaker identity: two clips of each of 12 speakers, InfoNCE on cosine similarity
            spks = [s_ for s_ in train_spk if len(by_spk[(s_, True)]) >= 2]
            pick = rng.choice(len(spks), 12, replace=False)
            clips = []
            for q in pick:
                pool = by_spk[(spks[q], True)]; a_, b_ = rng.choice(len(pool), 2, replace=False)
                clips += [crop(pool[a_], rng, 300), crop(pool[b_], rng, 300)]
            aud, ssl, f0r, vm, mask, N = tensors(clips)
            zc = ae.spk(feats(aud, N), ssl, mask, pitch_stats(f0r, (vm > 0) & mask))
            zc = torch.nn.functional.normalize(zc, dim=-1)
            sim = zc @ zc.t() / 0.1
            sim = sim - 1e4 * torch.eye(len(clips), device=DEV)
            target = torch.arange(len(clips), device=DEV) ^ 1                      # each clip's partner: 0<->1, 2<->3, ...
            lspk = torch.nn.functional.cross_entropy(sim, target)
            (W["spk"] * lspk).backward()
            L["spk"] = lspk.detach()
        opt.step()
        if step % 50 == 0:
            print(f"  step {step:5d} " + " ".join(f"{k} {v.item():.3f}" for k, v in L.items()) + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
