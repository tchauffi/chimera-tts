# chimera-tts

A text-to-speech voice made of physics, enhanced by AI. It is a differentiable PyTorch port of the
[CHIMERA](https://github.com/jamesondh/chimera-vocal-synth) physical vocal-tract synthesizer, turned into French and
English speech synthesis by learning from real speech.

CHIMERA simulates a human airway: lungs, vocal folds, a tube shaped by the tongue, jaw, lips and velum. Its
movements come from hand-written rules. Here every step of the physics is written in torch, so gradients flow from the
sound back to the movements. Neural networks learn the movements from real recordings, the airway's losses are fitted
to real formant bandwidths, and a small enhancer polishes the final spectrum.

```mermaid
flowchart TB
    T["Text (fr / en)"] --> G2P["Phones<br/>(espeak + the engine's planner)"]
    G2P --> P["Planner<br/>transformer"]
    R["Recording"] --> AE["Voice autoencoder<br/>mel + WavLM"]

    P -- "articulator + source<br/>tracks, 100 Hz" --> DYN
    AE -- "realized state<br/>+ voice code z" --> DYN

    subgraph PHYS ["Differentiable physics (torch port of CHIMERA)"]
        direction LR
        DYN["Articulator and<br/>source dynamics"] --> GEO["GeomNet<br/>articulators → airway areas"]
        GEO --> AIR["Airway model<br/>frequency domain, fitted losses"]
        SRC["Glottal source<br/>body + source knobs"] --> AIR
        DYN --> SRC
    end

    AIR -- "physics audio" --> ENH["Enhancer<br/>mel domain, voice code z"]
    ENH --> VOC["Vocos vocoder"]
    VOC --> OUT["Speech"]
    B["Body: male / female / child"] -.-> GEO
    B -.-> SRC
```

Text-to-speech and speech-to-speech share the physics: the planner turns phones into movements; the voice
autoencoder reads a recording's movements, source and voice, and the physics re-speaks them. Every arrow is
differentiable, from the sound back to the movements.

How the parts learn from real speech:

```mermaid
flowchart TB
    REAL["Real speech<br/>MLS French, LibriTTS-R, EARS, VocalSet"]
    REAL --> AE["Voice autoencoder<br/>analysis by synthesis: recording → state → physics → audio ≈ recording"]
    AE -- "realized articulation and source<br/>per frame (targets)" --> PL["TTS planner<br/>phones → tracks, Laplace prior"]
    AE -- "physics re-synthesis<br/>paired with the real recording" --> EN["Enhancer<br/>physics mel → real mel"]
    REAL -- "formant bandwidths" --> LOSS["Airway losses<br/>(softer, less metallic)"]
    ENG["Original CHIMERA engine (Rust)"] -- "areas, transfer functions" --> GN["GeomNet + airway port<br/>(matches Rust to ~1e-11 dB)"]
```

**Listen:** <https://tchauffi.github.io/chimera-tts/>. **Models:** <https://huggingface.co/tchauffi/chimera-tts> (CC BY-NC 4.0, see [Licenses](#licenses)).
**Write-up:** `docs/diff-chimera.pdf`. **Running notes, numbers and dead ends:** `TODO.md`.

## What is in here

```
src/diff_chimera/    the differentiable voice
  transfer.py, elements.py, geom.py, tract.py, model.py   the engine's frequency-domain airway, ported (matches Rust to ~1e-11 dB)
  geomnet.py          a learned surrogate: articulators (+ body) ─► airway areas
  renderer.py         source, articulator/source dynamics, airway losses, rendering; Pipeline (control tracks ─► audio)
  planner.py          the TTS planner (phones ─► tracks; style input, prior scale head, per-frame source knobs)
  voice_ae.py         the voice autoencoder (speech ─► state + voice code; VAE; per-voice source knobs)
  enhancer.py         the mel-domain enhancer
  s2s.py              speech-to-speech features and state
  app/                the torch server for the original UI (Fit and Neural modes) and a minimal control page
exporter/            Rust tools on the engine: reference data, plans, FDTD renders, telemetry for videos
scripts/             data preparation, training, evaluation, examples, video clip builders
video/               the explainer and short videos (timelines rendered by the CHIMERA app)
docs/                the paper (LaTeX) and architecture figures
tests/               the torch airway against the Rust engine
```

## Setup

Python 3.13 and [uv](https://docs.astral.sh/uv/):

```
uv sync
source .venv/bin/activate
python scripts/download_models.py          # the trained models from Hugging Face into data/
```

The original CHIMERA app with our Neural and Fit modes lives on a branch of a fork:
<https://github.com/tchauffi/chimera-vocal-synth/tree/chimera-tts>. Clone it into `third_party/`:

```
git clone -b chimera-tts https://github.com/tchauffi/chimera-vocal-synth third_party/chimera-vocal-synth
cd third_party/chimera-vocal-synth
cargo build -p chimera-wasm --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/chimera_wasm.wasm src/wasm/chimera.wasm
npm install
cd ../../exporter && cargo build --release && cd ..
```

(`patches/` holds the same changes as patches against upstream, for reference.)

## Run

```
scripts/run_original_ui.sh      # the CHIMERA app on :5174 with the torch server on :8791
```

In the app's **Neural** tab, type French or English text: the planner speaks it through the differentiable physics
with the body chosen on the head (male / female / child, any blend), or with a voice imitated from a recording. The
face, tube and vowel map follow the articulators the server used. The **Fit** tab fits the articulators to a vowel in
a recording.

From Python:

```python
from diff_chimera.app.neural import Neural
N = Neural()
r = N.speak({"text": "Hello! I am made of physics.", "lang": "en", "body": {"female": 0.0, "child": 0.0},
             "enhance": True, "strength": 1.0})
# r["wav"]: base64 WAV (24 kHz); r["frames"]: the articulator tracks; r["words"]: word timings
```

Env overrides select other models: `NEURAL_PLANNER`, `NEURAL_ENHANCER`, `NEURAL_VOICE_AE`, `NEURAL_PAIRS` (e.g. the
newer stack: `planner_stageC_sB.pt`, `enhancer_k2s.pt`, `voice_ae_real_knobs2sing.pt`, `enh/zmean_k2s.npz`).

Singing (melody and lyrics from a score file, the engine's timing): `python scripts/sing.py <dir> [base|sung|held]`,
with `exporter/target/release/sing_dump` making the plan (see `data/sing/score_template.json` in the script's doc).

## Results, briefly

Held-out sentences, Whisper base word error rate (lower is better; real speech is about 5 %):

| | English | French |
|---|---|---|
| original CHIMERA (rules, FDTD engine) | 29.6 % | 75.1 % |
| this project (planner sB, damped physics, enhancer) | 15.6 % | 34 to 36 % |

(20 English and 40 French sentences held out of training; male voice; greedy decoding.)

Speech-to-speech of unseen speakers keeps the words and much of the voice; imitating a specific voice from a short
recording does not work well yet (the planner's articulation and prosody are speaker-independent). See `TODO.md`.

## Training data

- [Multilingual LibriSpeech](https://www.openslr.org/94/) (French), CC BY 4.0
- [LibriTTS-R](https://www.openslr.org/141/) (English, train-clean-100), CC BY 4.0
- [EARS](https://github.com/facebookresearch/ears_dataset), CC BY-NC 4.0
- [VocalSet](https://zenodo.org/records/1193957) (singing), CC BY 4.0

Pretrained parts: [WavLM Base+](https://huggingface.co/microsoft/wavlm-base-plus) (features),
[Vocos](https://huggingface.co/charactr/vocos-mel-24khz) (vocoder), [Whisper](https://github.com/openai/whisper) via
faster-whisper (alignment and evaluation), [ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
(speaker-identity experiments).

## Licenses

- Code: MIT (`LICENSE`). CHIMERA is MIT, © Jameson Hodge.
- Models: CC BY-NC 4.0. The voice autoencoders were trained with EARS (non-commercial), and the planners and
  enhancers are trained on their outputs.

## Responsible use

The voices here are synthetic. Do not use this to imitate a real person without their consent, or to pass synthetic
speech off as a real recording.
