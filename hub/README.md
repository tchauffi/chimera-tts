---
license: cc-by-nc-4.0
language:
- en
- fr
library_name: pytorch
pipeline_tag: text-to-speech
tags:
- speech-synthesis
- articulatory-synthesis
- physical-modeling
- differentiable-physics
- speech-to-speech
datasets:
- facebook/multilingual_librispeech
- mythicinfinity/libritts_r
---

# chimera-tts

Trained models for [chimera-tts](https://github.com/tchauffi/chimera-tts): a text-to-speech voice made of physics,
enhanced by AI. It is a differentiable PyTorch port of the [CHIMERA](https://github.com/jamesondh/chimera-vocal-synth)
vocal-tract synthesizer, which learns its movements from real speech, French and English.

The models are not standalone networks. They plug into the differentiable physics in the code repository:
`python scripts/download_models.py` there puts these files in `data/` with the same paths.

## Files

| File | What it is |
|---|---|
| `data/geomnet_body.pt`, `data/geomnet.pt` | GeomNet: articulators (+ body) → airway areas (a surrogate of the engine's geometry) |
| `data/renderer_losses.pt`, `renderer_calib_v7.pt`, `renderer_calib_v4.pt`, `renderer_breathy.pt` | calibrations of the torch renderer (airway losses fitted to real formant bandwidths: `renderer_losses`) |
| `data/body_scaling.json` | how the airway scales with the body (male / female / child) |
| `data/planner_stageC_zB2.pt` | TTS planner (phones → articulator and source tracks), the interface default |
| `data/planner_stageC_sB.pt` | planner with a voice-style input and a prior scale head (`data/style-mean.npz`: the average style code) |
| `data/planner_stageC_k2s.pt` | planner trained on `voice_ae_real_knobs2sing` states, with per-frame voice quality, aspiration and lung pressure |
| `data/planner_stageC_prosody.pt` | planner for the breath envelope |
| `data/voice_ae_real_z64all.pt` | voice autoencoder: speech → realized articulation + source + 64-d voice code (speech-to-speech) |
| `data/voice_ae_real_knobs2sing.pt` | voice autoencoder with per-voice source knobs and per-frame source controls, trained with singing (VocalSet) |
| `data/voice_ae_real_vae64.pt` | voice-style VAE (style codes for `planner_stageC_sB`) |
| `data/enhancer_damped.pt`, `enhancer_k2s.pt`, `enhancer_sing.pt` | mel-domain enhancers (physics output → natural speech spectrum, then Vocos), conditioned on a voice code and a domain (0 MLS, 1 clean speech, 2 singing) |
| `data/enh/zmean_damped.npz`, `zmean_k2s.npz` | the enhancers' average voice codes (for `enhancer_damped` and `enhancer_k2s`) |
| `data/encoder.pt`, `data/correction.pt`, `data/ref.json` | the Fit mode (articulators from a recorded vowel) and the reference data of the tests |

## Stacks

- **Interface default:** `planner_stageC_zB2` + `renderer_losses` + `voice_ae_real_z64all` + `enhancer_damped`
  (`zmean_damped`).
- **Newer:** `planner_stageC_sB` (or `planner_stageC_k2s`) + `voice_ae_real_knobs2sing` + `enhancer_k2s` (`zmean_k2s`).
  Select it with the `NEURAL_*` environment variables (see the code's README).

Word error rate (Whisper base) on held-out sentences: 15.6 % English and 34 to 36 % French, against 29.6 % and 75.1 %
for the original rule-based CHIMERA.

## Training data

- [Multilingual LibriSpeech](https://www.openslr.org/94/) French, CC BY 4.0
- [LibriTTS-R](https://www.openslr.org/141/) train-clean-100, CC BY 4.0
- [EARS](https://github.com/facebookresearch/ears_dataset), CC BY-NC 4.0
- [VocalSet](https://zenodo.org/records/1193957), CC BY 4.0

Features from [WavLM Base+](https://huggingface.co/microsoft/wavlm-base-plus); vocoder
[Vocos](https://huggingface.co/charactr/vocos-mel-24khz).

## License

CC BY-NC 4.0: non-commercial use, with attribution. The voice autoencoders were trained with EARS (CC BY-NC 4.0), and
the planners and enhancers learned from their outputs. The code is MIT.

## Limitations and responsible use

- French is markedly less intelligible than English.
- Imitating a specific person's voice from a short recording does not work well.
- Do not use these models to imitate a real person without their consent, or to pass synthetic speech off as a
  real recording.
