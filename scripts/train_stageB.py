"""Stage B: train the neural planner end to end through the differentiable CHIMERA pipeline on real French speech.

usage: python scripts/train_stageB.py [steps] [tag] [weights, e.g. mel=0.5,asr=1.0,anchor=1.0]
Planner (from stage A, data/planner.pt) -> control tracks -> ArticDynamics + SourceDynamics -> GeomNet -> calibrated renderer
(frozen) -> audio. Durations are forced to the real word timings (forced alignment) so generated and real audio line up
word by word; the duration predictor also learns those real word durations. Losses:
  mel      log-mel L1 against the real recording (16 kHz; both RMS-normalised, a shared floor 50 dB below the recording's
           peak so silence is not rewarded and the recording's background noise does not dominate)
  asr      Whisper-small teacher-forced NLL of the transcript, backpropagated through a torch port of Whisper's features
  adv      hinge GAN loss from a small mel discriminator (realism), trained alongside
  anchor   L1 to the frozen stage-A planner's effective articulator targets / weights and its realised source state
           (breath gate, log f0, abduction, closure): keeps articulation plausible and the voice switched on
  dur      log word durations against the real ones
Writes data/planner_stageB_<tag>.pt, and audio snapshots at every validation to data/stageB_samples/<tag>/ (open index.html).
"""
import copy
import math
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.utils.checkpoint
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from diff_chimera.geomnet import load_geomnet
from diff_chimera.planner import Planner
from diff_chimera.renderer import CTRL_HZ, Pipeline, Renderer, SourceDynamics, load_calibration

DEV = "cuda"
W = dict(mel=1.0, asr=1.0, adv=0.1, anchor=1.0, dur=0.5)
MEL_FLOOR_DB = 50.0
BS = 2
LR = float(os.environ.get("LR", "1e-4"))
ACC = int(os.environ.get("ACC", "1"))          # gradient accumulation (effective batch BS * ACC)
VAL_EVERY = int(os.environ.get("VAL_EVERY", "250"))
INIT = os.environ.get("INIT")                  # start from this planner checkpoint instead of stage A (the anchor stays stage A)


# ------------------------------------------------------------------ data
def seg_batch(items, vocab):
    B = len(items); S = max(len(d["tok"]) for d in items); Wn = max(len(d["word_real"]) for d in items)
    L = lambda: torch.zeros(B, S, dtype=torch.long, device=DEV)
    seg = dict(tok=L(), kind=L(), stress=L(), flags=torch.zeros(B, S, 3, device=DEV), mask=torch.zeros(B, S, dtype=torch.bool, device=DEV),
               params=torch.zeros(B, 26, device=DEV))
    member = torch.zeros(B, S, Wn, device=DEV)      # segment -> word membership
    pause = torch.zeros(B, S, device=DEV)            # pause durations (given)
    real = torch.ones(B, Wn, device=DEV); wmask = torch.zeros(B, Wn, device=DEV)
    for b, d in enumerate(items):
        n = len(d["tok"])
        seg["tok"][b, :n] = torch.tensor([vocab.get(s, 0) for s in d["tok"]]); seg["kind"][b, :n] = torch.tensor(d["kinds"])
        seg["stress"][b, :n] = torch.tensor(d["stress"]); seg["flags"][b, :n] = torch.tensor(d["flags"]); seg["mask"][b, :n] = True
        for i, k in enumerate(d["word_of"]):
            if k >= 0: member[b, i, k] = 1
            else: pause[b, i] = d["durs"][i]
        real[b, :len(d["word_real"])] = torch.tensor(d["word_real"]); wmask[b, :len(d["word_real"])] = 1
    return seg, member, pause, real, wmask


def forced_durations(logd, member, pause, real):
    """Scale each word's predicted segment durations so the word lasts as long as in the recording; pauses as recorded."""
    d = torch.exp(logd)
    word_pred = torch.einsum("bs,bsw->bw", d, member)
    scale = real / word_pred.clamp_min(1e-4)
    return d * torch.einsum("bsw,bw->bs", member, scale) + pause, word_pred


def frame_times(F):
    k = torch.arange(1, F + 1, device=DEV, dtype=torch.float64)
    return (torch.ceil(7.5 * k) / CTRL_HZ).float()


# ------------------------------------------------------------------ Whisper features in torch (differentiable)
class WhisperLoss(nn.Module):
    def __init__(self, name="openai/whisper-small"):
        super().__init__()
        self.proc = WhisperProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16).to(DEV).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tok = self.proc.tokenizer
        self.tok.set_prefix_tokens(language="french", task="transcribe", predict_timestamps=False)
        self.n_prefix = len(self.tok.prefix_tokens)
        self.register_buffer("filters", torch.tensor(self.proc.feature_extractor.mel_filters, dtype=torch.float32))  # [201, 80]
        self.register_buffer("window", torch.hann_window(400))

    def features(self, audio16):
        x = torch.nn.functional.pad(audio16, (0, 480000 - audio16.shape[1]))
        st = torch.stft(x, 400, 160, window=self.window, return_complex=True)[..., :-1]
        mel = torch.einsum("bft,fm->bmt", st.abs() ** 2, self.filters)
        logs = torch.log10(mel.clamp_min(1e-10))
        logs = torch.maximum(logs, logs.amax(dim=(1, 2), keepdim=True) - 8.0)
        return (logs + 4.0) / 4.0

    def forward(self, audio16, texts):
        feats = self.features(audio16).half()
        ids = self.tok([" " + t for t in texts], padding=True, return_tensors="pt")
        labels, mask = ids.input_ids.to(DEV), ids.attention_mask.to(DEV)
        logits = self.model(input_features=feats, decoder_input_ids=labels[:, :-1]).logits.float()
        logp = torch.log_softmax(logits, -1).gather(-1, labels[:, 1:, None])[..., 0]
        tm = mask[:, 1:].float(); tm[:, : self.n_prefix - 1] = 0
        return (-(logp * tm).sum(1) / tm.sum(1).clamp_min(1)).mean()


# ------------------------------------------------------------------ discriminator on log-mels
class MelD(nn.Module):
    def __init__(self):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(sn(nn.Conv2d(1, 32, 3, (1, 1), 1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(32, 64, 3, (2, 2), 1)), nn.LeakyReLU(0.2),
                                 sn(nn.Conv2d(64, 128, 3, (2, 2), 1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(128, 128, 3, (2, 1), 1)), nn.LeakyReLU(0.2),
                                 sn(nn.Conv2d(128, 1, 3, 1, 1)))

    def forward(self, m):
        return self.net(m[:, None])


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    tag = sys.argv[2] if len(sys.argv) > 2 else "v1"
    if len(sys.argv) > 3:
        for kv in sys.argv[3].split(","):
            k, v = kv.split("="); W[k] = float(v)
    print("loss weights:", W, flush=True)
    best_asr = float("inf")
    data = torch.load("data/stageB_fr.pt", weights_only=False)
    tr = [d for d in data if d["split"] == "train"]; va = [d for d in data if d["split"] == "val"][:32]
    audio = {}
    for d in data:
        if d["utt"] not in audio:
            y, sr = sf.read(f"data/corpora/mls_french_male/{d['utt']}.flac", dtype="float32"); assert sr == 16000
            audio[d["utt"]] = y
    ck = torch.load("data/planner.pt", weights_only=False)
    planner = Planner(ck["vocab"]).to(DEV); planner.load_state_dict(ck["state"])
    anchor = copy.deepcopy(planner).eval()
    for p in anchor.parameters(): p.requires_grad_(False)
    if INIT:
        planner.load_state_dict(torch.load(INIT, weights_only=False)["state"]); print("initialised from", INIT, flush=True)
    r = load_calibration(Renderer(geomnet=load_geomnet()), "data/renderer_calib_v6.pt")
    for p in r.parameters(): p.requires_grad_(False)
    pipe = Pipeline(r)
    to16 = torchaudio.transforms.Resample(24000, 16000).to(DEV)
    melspec = torchaudio.transforms.MelSpectrogram(16000, n_fft=1024, hop_length=160, n_mels=80, f_min=40, f_max=8000, power=1.0).to(DEV)
    rms = lambda x: x.pow(2).mean(1, keepdim=True).sqrt() + 1e-9

    def mel_pair(y, ref):
        Mg, Mr = melspec(y / rms(y)), melspec(ref / rms(ref))
        floor = Mr.amax(dim=(1, 2), keepdim=True) * 10 ** (-MEL_FLOOR_DB / 20)
        return torch.log(Mg + floor), torch.log(Mr + floor)

    def src_state(v, w, f0b):
        sd = SourceDynamics(pipe.base_abduction, pipe.pressure, f0b[:, None])
        names = ("abduction", "closure", "breath", "f0")
        return sd({f"{c}_v": v[..., 17 + i] for i, c in enumerate(names)} | {f"{c}_w": w[..., 17 + i] for i, c in enumerate(names)})
    asr = WhisperLoss().to(DEV)
    D = MelD().to(DEV)
    opt = torch.optim.AdamW(planner.parameters(), lr=LR, weight_decay=1e-4)
    optD = torch.optim.AdamW(D.parameters(), lr=2e-4, betas=(0.5, 0.9))

    def run(items, train=True):
        seg, member, pause, real, wmask = seg_batch(items, planner.vocab)
        h, logd = planner.encode(seg)
        durs, word_pred = forced_durations(logd, member, pause, real)
        F = int(math.ceil(max(d["audio_end"] - d["audio_start"] for d in items) / 0.01))
        t = frame_times(F)[None].expand(len(items), -1)
        v, w = planner.decode(h, seg, durs, t, t_start=0.11)
        with torch.no_grad():
            ha, _ = anchor.encode(seg)
            va_, wa_ = anchor.decode(ha, seg, durs, t, t_start=0.11)
        f0b = torch.full((len(items),), 110.0, device=DEV)
        if train:
            # recompute the renderer in the backward pass instead of storing its intermediates (RNG state is replayed)
            y24 = torch.utils.checkpoint.checkpoint(lambda a, b: pipe(a, b, t[0], f0b)[0], v, w, use_reentrant=False)
        else:
            y24 = pipe(v, w, t[0], f0b)[0]
        y16 = to16(y24)
        refs = []
        for d in items:
            s0 = int(round(d["audio_start"] * 16000))
            lead = max(0, -s0)  # a crop can start before the file (first word within 0.11 s of the start): leading silence
            a = audio[d["utt"]][max(0, s0): s0 + y16.shape[1]]
            a = np.pad(a, (lead, 0))[: y16.shape[1]]
            refs.append(np.pad(a, (0, y16.shape[1] - len(a))))
        ref = torch.tensor(np.stack(refs), device=DEV)
        Mg, Mr = mel_pair(y16, ref)
        l_mel = (Mg - Mr).abs().mean()
        l_asr = asr(y16 / (y16.abs().amax(1, keepdim=True) + 1e-6) * 0.5, [d["text"] for d in items])
        base = r.dyn.neutral.expand_as(v[..., :17])
        l_anchor = (r.dyn.target(v[..., :17], w[..., :17], base) - r.dyn.target(va_[..., :17], wa_[..., :17], base)).abs().mean() + 0.1 * (w - wa_).abs().mean()
        sg = src_state(v, w, f0b)
        with torch.no_grad():
            sa = src_state(va_, wa_, f0b)
        l_anchor = l_anchor + (sg["gate"] - sa["gate"]).abs().mean() + (torch.log(sg["f0"]) - torch.log(sa["f0"])).abs().mean() \
            + 2.0 * (sg["abduction"] - sa["abduction"]).abs().mean() + (sg["closure"] - sa["closure"]).abs().mean()
        l_dur = ((torch.log(word_pred.clamp_min(1e-3)) - torch.log(real)).abs() * wmask).sum() / wmask.sum()
        return dict(mel=l_mel, asr=l_asr, anchor=l_anchor, dur=l_dur, rms=rms(y24).mean()), Mg, Mr

    print(f"lr {LR}, batch {BS} x {ACC} accumulation, val every {VAL_EVERY}", flush=True)
    from stageB_samples import Sampler  # audio snapshots at every validation, to follow training by ear
    sampler = Sampler(pipe, f"data/stageB_samples/{tag}", va, audio, seg_batch, forced_durations)
    rng = random.Random(0); t0 = time.time(); skipped = 0
    for step in range(steps):
        opt.zero_grad()
        for _ in range(ACC):
            items = rng.sample(tr, BS)
            L, Mg, Mr = run(items)
            bad = [k for k in ("mel", "asr", "anchor", "dur") if not torch.isfinite(L[k])]
            if bad:  # a non-finite forward pass: skip this micro-batch
                skipped += 1; print(f"  step {step}: non-finite {bad} on {[d['utt'] for d in items]}, skipped", flush=True); continue
            if W["adv"] > 0:  # discriminator step
                dr, df = D(Mr), D(Mg.detach())
                lossD = torch.relu(1 - dr).mean() + torch.relu(1 + df).mean()
                optD.zero_grad(); lossD.backward(); optD.step()
                L["adv"] = -D(Mg).mean()
            else:
                lossD = L["adv"] = torch.zeros((), device=DEV)
            loss = sum(W[k] * L[k] for k in W) / ACC
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
        if not torch.isfinite(gn):  # a non-finite gradient (e.g. a degenerate area in the renderer's backward): skip the update
            skipped += 1; print(f"  step {step}: non-finite gradient norm on {[d['utt'] for d in items]}, update skipped ({skipped} so far)", flush=True)
            opt.zero_grad(); continue
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"  step {step:4d} " + " ".join(f"{k} {L[k].item():.3f}" for k in W) + f" | D {lossD.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
        if step % VAL_EVERY == 0 or step == steps - 1:
            planner.eval()
            with torch.no_grad():
                vals = [run(va[i:i + BS], False)[0] for i in range(0, len(va), BS)]
            planner.train()
            mv = {k: float(np.mean([v[k].item() for v in vals])) for k in ("mel", "asr", "anchor", "dur", "rms")}
            print(f"  [val] " + " ".join(f"{k} {v:.3f}" for k, v in mv.items()), flush=True)
            torch.save(dict(state=planner.state_dict(), vocab=ck["vocab"]), f"data/planner_stageB_{tag}_last.pt")
            sampler.snapshot(planner, f"step{step:04d}")
            if mv["asr"] < best_asr:  # keep the most intelligible checkpoint (validation Whisper likelihood)
                best_asr = mv["asr"]
                torch.save(dict(state=planner.state_dict(), vocab=ck["vocab"], step=step, val=mv), f"data/planner_stageB_{tag}.pt")
                print(f"  saved best (val asr {best_asr:.3f}) at step {step}", flush=True)
    print(f"saved data/planner_stageB_{tag}.pt")


if __name__ == "__main__":
    main()
