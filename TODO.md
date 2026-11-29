# diff-chimera — work tracker

Goal: a physical voice latent space (speaker / style) that tweaks the CHIMERA body and source parameters, learned from
real speech, to synthesise any text in a chosen or imitated voice.

Legend: `[x]` done · `[~]` in progress · `[ ]` to do

## 1. Body-conditioned differentiable renderer (unblocks everything)
- [x] Map where the body enters the engine: geometry (`HumanVocalTract::new`: scale, pharynx, tongue_radius,
      lip_width), fixed airway (`HumanAirway::new`: trachea, nasal tract, tube lengths ×k, areas ×k²), source
      (amplitude ∝ fold_length·scale, open quotient + open_phase, abduction/chink ×k²), output gain
- [x] Exporter `geom_body`: exact geometry for any anatomy on a fixed 18+18 grid (= `geom_batch` for male, 5e-7)
- [x] Exporter dump `chimera-export ... [male|female|child|scale=K]`
- [x] Torch fixed airway as a function of k (`body.py`, `data/body_scaling.json`; exact power laws, 2e-16):
      |H| matches the engine to 1e-11 dB at k = 0.74..1.05; fixed 18+18 grid vs the engine's coarser preset grids:
      0.33 dB (female), 0.64 dB (child) (`scripts/check_body_transfer.py`)
- [x] GeomNet v2 (`data/geomnet_body.pt`, 768x5, articulators + anatomy): |H| error 0.19 dB male (v1: 0.26),
      0.16 female, 0.15 child, 0.18 random bodies; closures 86-88% (`train_geomnet.py ... body`)
- [x] Exporter: `"body": {"female": f, "child": c}` (engine BodyMix: planner blends per-body vowel targets, voice
      blends anatomy + source; default f0 blended)
- [x] Torch source and pipeline take a body: amplitude × fold_length·k, open quotient + open_phase, chink and
      abduction × k², output-gain ramp; default path unchanged (3e-5); demo `data/examples/bodies.html`
      (`scripts/body_demo.py`: f0 110/200/250 Hz as intended, mostly intelligible; planner not body-aware yet)
- [x] Paired dataset with varied bodies (3000 utterances, 3.9 h, `data/ds_bodies`; 15% male, random female /
      child blends, f0 at the blend's default); `dump_speech` writes per-utterance columns when the body changes the
      tract's section count; the body dataset keeps only the body-independent columns (controls, articulators, source)
- [x] Recalibrated across bodies (`data/renderer_calib_v7.pt`): held-out log-mel 0.723 -> 0.704 (male-like 0.708,
      female-like 0.645, child-like 0.766); the male-only constants already transferred (0.72 / 0.68 / 0.80)

## 2. Multi-speaker data
- [x] Sets: MLS French dev + test (36 speakers, 18 F / 18 M, 1.2 GB) and LibriTTS-R dev-clean + test-clean (~79
      speakers, 2.6 GB), both CC BY 4.0 (`scripts/download_multispeaker.py`); VCTK left out (11 GB, one archive)
- [x] Downloaded: 115 speakers (36 French 18 F / 18 M, 79 English; English gender from median pitch, the LibriSpeech
      speaker list is not served) -> `data/corpora/speakers_multi.json`
- [x] Features: `prep_s2s.py multi 6` (4922 recordings, 10.3 h), pYIN (`prep_s2s_f0.py multi`, up to 450 Hz),
      word alignment (`align_corpus.py multi`: 105,963 words, mean score 0.94)

## 3. Speech-to-speech v2 (content and pitch)
- [x] v1: encoder on FDTD speech (`train_s2s.py`), fine-tuned on real speech (`train_s2s_real.py`), evaluated
      (`eval_s2s.py`: WER base fr 78% / en 42% vs originals 41% / 19%; f0 error 12-14%)
- [ ] Whisper content loss (transcripts available), measured f0 fed directly, stronger physical anchoring
- [ ] Save last checkpoint too; select by content (WER proxy), not only mel + WavLM

## 4. Voice latent space (adversarial autoencoder)
- [x] `voice_ae.py`: SpeakerEncoder (attentive stats pooling -> z, 16-d), VoiceMap (z -> 6 body parameters in
      plausible ranges), FrameEncoder (S2S encoder conditioned on z + body), ZCritic (z vs N(0, I))
- [x] Stage 1 on synthetic speech with known bodies (`data/voice_ae.pt`): body scale recovered to 0.003 / 0.003 /
      0.010 (male / female-like / child-like), fold length 0.005-0.016, open phase 0.005-0.010; resynthesis
      0.87-0.96 vs ceiling 0.77-0.83. Applied to real speech before any real training, it already infers women
      smaller (scale 0.85-0.87 vs 0.92-0.97), shorter folds (0.60-0.64 vs 0.77-0.90), more open phase
- [x] Stage 2 v1 (lr 2e-5): content improved to step 750 (unseen Whisper NLL 1.00 -> 0.73) then diverged; the
      inferred bodies collapsed to the middle (men/women scale ~0.93 both): speaker differences went into the
      articulation, consistency + prior shrank z
- [x] Stage 2 v2 (+ body anchor to stage 1, f0 in the state anchor, consistency 0.1, lr 1e-5): unseen NLL 0.80,
      WavLM 0.667, bodies separated (men 0.96 / women 0.84); per recording ±0.005-0.04, averaging z helps
- [x] Found: French speakers (MLS, 16 kHz audio) all read as large bodies; low-passing English women at 8 kHz
      raises their inferred scale 0.01-0.03 (part of the cause)
- [x] v3 (`data/voice_ae_real_v3.pt`): pitch statistics into the speaker encoder, 8 kHz low-pass augmentation
      (stages 1 and 2), predicted f0 detached from reconstruction. Stage 1: scale error 0.003 / 0.004 / 0.006.
      Stage 2 on unseen speakers: Whisper NLL 1.07 -> 0.49, WavLM 0.597, mel 0.571, f0 0.022 (best of all runs,
      still improving at step 999). Bodies ordered but compressed: women 0.91-0.92, men 0.95-0.96 (presets 0.9 / 1.0);
      the French gap is narrower (0.920 vs 0.946) than the English (0.909 vs 0.964)
- [x] Imitation (`scripts/imitate.py`, demo `data/examples/imitate.html`): z averaged over a speaker's recordings,
      pYIN pitch, v5 planner through the body-conditioned pipeline; speaker similarity (WavLM x-vector) to the real
      voice, 6 unseen speakers: v3 imitated 0.693 (v2 0.671) vs default male 0.634, resynthesis 0.834 (v2 0.785);
      imitated > default for 5/6 (v2 4/6)
- [ ] Optional z refinement by analysis-by-synthesis (`--refine N`, untested)

## 4b. Next for the latent space
- [ ] Longer stage 2 (v3 was still improving), wider body separation (e.g. a per-speaker body target from pitch?)
- [ ] Style dims (rate, articulation) and an audio discriminator for realism

## 5. TTS conditioned on the voice
- [ ] Planner conditioned on z (or its style part); stage B on multi-speaker data
- [ ] English stage B (LibriTTS-R / VCTK)
- [ ] Evaluate: WER (Whisper + a non-Whisper judge), realism, speaker similarity (embedding cosine) per target voice

## 6. Naturalness (the renderer is the bottleneck: real speech resynthesised through the physics scores
##    realism -1.2..-1.5 vs real +6.4, TTS v5 -2.05)
- [x] MOS metric: UTMOS via torch.hub was blocked (remote code); torchaudio SQUIM_SUBJECTIVE (BVCC + DAPS, CC BY-NC)
      rates TTS v5 4.38 above real recordings 4.34: not usable for this question (`scripts/naturalness.py`)
- [x] Source micro-variation (jitter, shimmer, drift; `Renderer.jitter/shimmer/drift`): no measurable effect on the
      WavLM realism metric (`scripts/source_sweep.py`); listening page `data/examples/naturalness.html`
- [x] Voice quality control `vq` (open quotient, skew, closure sharpness, aspiration together) and `asp`: constant
      breathy (vq -0.6) +0.16 realism on S2S resynthesis; learned per frame by the voice autoencoder (v4, EXTRA=2):
      collapsed to a near-constant +0.07, no gain. v4's extra training itself: S2S realism -0.08 -> +0.54, unseen
      Whisper NLL 0.49 -> 0.42 (`data/voice_ae_real_v4.pt`). Real recordings +5.2
- [x] v5 (H1-H2 / H1-H4 targets + multi-period discriminator + trainable global source): voice-quality error 7.5 ->
      6.4 dB, mel 0.534 -> 0.506, but realism +0.54 -> +0.41..0.52; learned vq still ~constant; the discriminator
      pushed the closure sharper (more pressed), against the H1-H2 target
- [x] Diagnosis: the engine's pulse is ~6 dB too pressed in H1-H2 vs real speech. A breathier pulse (vq -1 shape:
      open quotient +0.15, skew 0.50, sharpness 0.25, noise unchanged) matches H1-H2 (bias +0.5 dB) and gives the
      best realism yet on resynthesis: +0.53 -> +0.77, Frechet 1.51 -> 1.40 (`data/renderer_breathy.pt`).
      TTS v5 through it: realism -2.08 -> -1.89, WER 37.8 -> 40.7% (one seed; planner trained on the old pulse).
      A/B page `data/examples/breathy.html`
- [ ] Retrain stage B (TTS) and the voice autoencoder with the breathy pulse as the base; then the post-filter
- [ ] Waveform discriminators (multi-period / multi-scale) on the learnable renderer and source parameters
- [x] Vocoder probe (Vocos, 24 kHz, LibriTTS; `scripts/vocoder_probe.py`): re-vocoding real speech keeps it real
      (+5.19 -> +4.95); re-vocoding the physics alone barely helps (TTS -1.98 -> -1.89, S2S +0.46 -> +0.12): the
      unnaturalness is in the spectral content, not the phase -> a mel enhancer is needed
- [x] Enhancer mode (`enhancer.py`, `train_enhancer.py`, `data/enhancer.pt`): residual mel-to-mel (10 M params,
      conditioned on the voice latent z and the corpus) trained on 4922 pairs (physics resynthesis, real recording;
      9.2 h, `build_enhancer_data.py`), L1 + mel critic + feature matching; Vocos renders the waveform.
      Unseen speakers' resynthesis: realism +0.89 -> +3.28 (real +4.79), speaker similarity 0.771 -> 0.921.
      TTS: full strength realism -1.89 -> -0.20 but WER 40.5 -> 50.4%; half strength -0.71 at WER 41.5% (no loss).
      Imitation similarity 0.595 -> 0.619. Nonsense control inconclusive (Whisper hallucinates on babble: 7.9 vs 9.0
      words per clip). Page `data/examples/enhancer.html` (`enhance_eval.py`)
- [ ] Enhancer for TTS at full strength: train with TTS-domain inputs (no real pair) under a Whisper content loss,
      a critic vs real mels and a bounded change; a better nonsense control (listening, phoneme-level ASR)
- [x] Diagnosis: through the same renderer + enhancer, real trajectories (S2S) reach realism +3.28, the TTS planner's
      -0.20: the remaining TTS gap is the planner (articulation, prosody), not the sound generation
- [~] Stage C (`prep_stageC.py`, `train_stageC.py`): the planner (from v5, + a zero-initialised body input,
      `planner.load_planner(n_voice=6)`) trained on the voice autoencoder's trajectories of 103 real speakers
      (5487 word-aligned 8-word crops, fr + en; 57% of crops skipped: espeak words vs aligned words), pitch normalised
      to 110 Hz per speaker, real word timings; no renderer in the loop. Evaluation `eval_planners.py` (fr + en, physics
      / enhancer 50 % / 100 %). Full stage C FAILED: realism classifier up (fr physics -1.89 -> +0.32) but WER 41 -> 90 %
      (fr), 33 -> 80 % (en), Frechet 1.93 -> 4.00, speech 27 % faster. Cause (likely): only word-level alignment, so
      frame regression onto real trajectories blurs the articulation within words. Lesson: the realism classifier alone
      can be fooled; judge with Frechet and WER too
- [x] Stage C prosody-only (`planner_stageC_prosody.pt`: art=0, strong articulation and duration anchors to v5):
      realism up, WER still 41 -> 71 %. Channel ablation onto v5's tracks (24 fr sentences): abduction from real speech
      WER 70 % (too breathy: do not transfer); breath gate realism -1.83 -> -0.45 (WER +11); pitch alone WER +9, no
      realism gain (suspect unvoiced-frame pitch); closure no effect
- [x] Breath gate blended at 75 %: realism -1.89 -> -0.64 at equal WER, BUT REJECTED BY LISTENING: it fills the gaps
      between words with murmurs / puffs ("fake onomatopoeias"): audible in 98 % of frames vs 82-94 %. The realism
      classifier rewarded it. Reverted (BREATH_BLEND = 0). Rule: judge every change by ear + WER + Frechet, not the
      classifier alone
- [ ] Pitch contour from real speech without the WER cost (constrain the unvoiced frames; Whisper-loss fine-tune)
- [x] Phone-level alignment (`align_phones.py`, facebook/wav2vec2-xlsr-53-espeak-cv-ft + forced_align): 5486 / 5487
      crops; word boundaries from the word alignment with gaps < 60 ms folded in (the old timeline dropped them and
      drifted), phone boundaries midway between CTC spikes -> `data/stageC_phones.pt`
- [x] Stage C v2 (`planner_stageC_phones.pt`, PHONES=1): articulation only, durations forced to the real phones in
      training, speaking rate / breath / breathiness / pitch anchored to v5. French: realism -1.89 -> +0.17 physics
      (WER 41 -> 44 %), -0.74 -> +0.82 with the enhancer at 50 % (WER 43 -> 41 %); English smaller gain, WER +3..7;
      Frechet slightly worse; no gap filling (audible 82-94 %). A/B `data/examples/planners.html` (awaiting listening)
- [x] Enhancer fine-tuned with a Whisper loss on TTS outputs (`train_enhancer_tts.py`): did not work (held-out NLL
      1.41 -> 1.40 at best, physics 1.11), the gradient through the vocoder is too weak
- [x] TTS-domain pairs (`build_tts_pairs.py`: each real crop's words spoken by the planner with the real phone timing,
      the speaker's body and pitch range; 5486 pairs, 4.7 h) + fine-tune on resynthesis + TTS pairs (`train_enhancer.py`,
      PAIRS=..., INIT=...: `data/enhancer_ttsmix.pt`, now the UI default). Better than the original on realism, Frechet and
      WER: English at 100 % +0.86 / 1.36 / 34.4 % (physics -1.84 / 1.96 / 33.3 %); French best at 50 % (full strength
      still costs ~9 WER points). Stage C v2 + new enhancer: French 50 % +1.11 / 1.74 / 42.7 %
- [ ] Listening verdict on stage C v2 (`data/examples/planners.html`) before making it the UI's planner
- [ ] UI: strength default per language (English 100 %, French 50 %)

## 7. The original UI
- [x] Neural mode in the original CHIMERA UI (`patches/0003-neural-mode.patch`; the three patches apply in order to a
      fresh upstream checkout): text (fr / en) -> planner v5 -> torch physics with the UI's body (or an imitated voice)
      -> optional enhancer; the face, tube and vowel map follow the server's articulators during playback. Server:
      `src/diff_chimera/app/neural.py` (`/api/neural/info|speak|voice`), 0.06 s per sentence once loaded
- [ ] `bun run lint:layout` / e2e not run (bun is not installed here); checked with tsc and a Firefox screenshot

## 8. Imitation (round 2)
- [~] More, more natural voices (`download_more_voices.py`): MLS French train (142 speakers, 80 F / 62 M) and EARS
      (24 speakers, 11 F / 13 M, CC BY-NC) done; LibriTTS-R train-clean-100 (247) still downloading.
      Features `prep_s2s.py more` (2924 clips, 8.8 h: 1844 MLS with text, 1080 EARS 8 s chunks without text), pYIN,
      word alignment (`align_corpus.py more`: 52,763 words, score 0.92)
- [x] Bigger voice space: z 16 -> 64 (stage 1 `data/voice_ae_z64.pt`: same body accuracy as z16); stage 2 on old + new
      speakers (SETS=multi,more) with a speaker-identity InfoNCE loss (12 speakers x 2 clips per step); held-out: the
      10 previous unseen speakers + 8 French + 4 EARS new ones -> `data/voice_ae_real_z64.pt`. Identity from z on the 22
      unseen speakers: nearest-clip speaker ID 16% -> 35% (chance 5%), EER 36.4% -> 22.3% (v4 -> z64); resynthesis
      reconstruction about the same (unseen mel 0.55, ssl 0.59)
- [x] Enhancer retrained with the 64-d z: `build_enhancer_data.py` (AE=z64, SETS=multi,more, 7846 recordings, 16.7 h) ->
      `data/enh/pairs_z64.npz`, `build_tts_pairs.py` -> `tts_pairs_z64.npz`, `train_enhancer.py 20000 z64` ->
      `data/enhancer_z64.pt` (TTS-pair val L1 1.105 -> 1.070). Imitation of the 22 unseen speakers (stage C, judged on
      another clip; page `data/examples/imitate_z64.html`): ID among 22 14% -> 27% (real 86%), margin +0.085 -> +0.103.
- [ ] Not yet in the UI (neural.py still loads v4 + enhancer_ttsmix): switch after a listening check
- [x] LibriTTS-R train-clean-100 (247 speakers, 123 F / 124 M, genders from SPEAKERS.txt): `prep_s2s.py lttr 3` (6732
      utterances, 11.2 h), pYIN, `align_corpus.py lttr`; 8 of them held out. Stage 2 on SETS=multi,more,lttr (about 520 speakers, 2500 steps) -> `data/voice_ae_real_z64all.pt`:
      identity from z on the same 22 unseen speakers 35% -> 51%, EER 22.3% -> 15.4%. Enhancer pairs rebuilt with it
      (one file per corpus, `pairs_z64all_{multi,more,lttr}.npz` + `tts_pairs_z64all.npz`: one process each, the joint
      build ran out of RAM) -> `data/enhancer_z64all.pt` (unseen L1 0.657 vs 0.695 for enhancer_ttsmix, TTS-pair val
      1.068). End-to-end imitation of the 22 unseen speakers: no gain over the z64 stack (ID 23% -> 14%, margin +0.103
      -> +0.105; one speaker = 4.5 points, so the ID number is noisy). The better latent does not reach the output:
      the bottleneck is downstream (speaker-independent articulation and prosody)
- [ ] Style vector from the reference (pitch range, rate, voice quality) conditioning the planner
- [ ] Retrain voice autoencoder, stage C, enhancer on the larger set; re-test imitation (held-out + the 4 voices)
- [x] Speaker adaptation (`scripts/adapt_speaker.py`): enhancer copy fine-tuned 300 steps on the target's own
      (physics resynthesis, recording) pairs, half of each batch from the general TTS pairs. 20 unseen speakers with
      3+ clips, ~1-2 min of reference each, z64 stack: ID among 20 20% -> 25%, margin +0.099 -> +0.127. Small gain:
      the planner's articulation and prosody stay speaker-independent, the enhancer only polishes
- [x] Joint adaptation through the simulation (`scripts/adapt_joint.py`): planner + body + z + enhancer, one loss on
      the speaker's phone-aligned crops (`prep_stageC.py` UNSEEN=1 -> `data/stageC_unseen_phones.pt`). 10 unseen
      speakers, 300 steps, new sentences judged on held-out clips:
        general  margin +0.128, ID 15%, held-out mel 1.288, WER 33.0%
        enh      margin +0.209, ID 35%, held-out mel 1.168, WER 34.4%   <- best
        joint    margin +0.188, ID 40%, held-out mel 1.230, WER 75.0%   (planner overfits, intelligibility lost)
      Body parameters move a lot but do not help. BY EAR (user): the general model sounds better than both adapted
      versions; the x-vector gains do not match perception. Adaptation not adopted.
- [~] Metallic timbre (user: "the issue is voice tone and metallic voice"): `scripts/diag_metallic.py` on aligned
      pairs: Vocos alone transparent, source periodicity / HF harmonicity as real, but formant bandwidths 20-40 % too
      narrow in the physics (B2 161 / B3 132 Hz vs 240 / 228; enhancer leaves B2 -22 %) = ringing. Added learnable airway
      losses (transfer_function `losses`: r_scale, sqrt(f) resistance r_sqrt, wall_scale; Renderer.losses()). Mel-loss
      fit over-widens (B2 407); a direct bandwidth grid gives r_sqrt 5.0 -> B1-B3 172 / 248 / 219 vs real 165 / 225 / 245
      -> `data/renderer_losses.pt`. Enhancer retrained on the damped physics (`build_enhancer_data.py` / `build_tts_pairs.py`
      env LOSSES; `pairs_damped_*.npz`, INIT enhancer_z64all, 12k steps -> `data/enhancer_damped.pt`; unseen L1 0.645,
      TTS 1.053). `scripts/eval_stack.py` (TTS, male, 40 FR + 20 EN):
        current 50%  FR realism +1.12 WER 40.5% | EN +0.10 33.3% | TTS B2 134 / 119 Hz
        damped 50%   FR +0.94 39.8%             | EN +0.12 30.6% | B2 165 / 150 Hz
        damped 100%  FR +1.45 45.9%             | EN +1.15 37.6% | B2 142 / 131 Hz
      Reel `data/examples/stack/reel.wav` sent; verdict (2026-11-28): "3 looks better" (damped, 100 %). UI switched: neural.py FILES = renderer_losses / voice_ae_real_z64all / enhancer_damped / pairs_damped_multi, default strength 1.0 (server + NeuralPanel.tsx + patches/0003)
- [ ] Next for imitation: joint with a frozen articulation (planner pitch / timing only) or a much stronger anchor;
      adapt longer / also optimise z and body on the reference; prosody from the reference
      (pitch range, speaking rate -> duration scale)

## Done recently
- [x] Stage B TTS v5: WER base 38.6% (FDTD engine 76.5%), realism −2.05 (engine −8.55); docs updated
- [x] Listening pages: `data/examples/index.html` (FR + EN TTS, S2S), `data/stageB_samples/*/index.html`

## Housekeeping
- [ ] Docs: S2S and body-conditioned renderer sections
- [ ] Nothing committed to git yet: decide what to commit

## Planner from the autoencoder's trajectories at scale (2026-11-28)
- [x] Exporter bug: the Rust planner splits diphthongs (aɪ -> a ɪ), so `plan_segments` dropped every word index when the
      planned and input segment counts differed: 87 % of English stage C crops skipped, and wrong word-final flags at
      inference for most English sentences. Fixed (`exporter/src/lib.rs` segment_owners). The flag fix alone: current
      planner EN WER 37.6 -> 31.2 %.
- [x] Stage C data with z64all over multi + more + lttr (`prep_stageC.py` SET/AE, per-word IPA fallback,
      `align_phones.py` SET): 35 227 crops (was 5 487), English ~23k (was ~1k). `train_stageC.py` DATA, INIT, BALANCE.
- [x] Crop edges: in ~80 % of crops the next word starts < 0.2 s after the last one (median 0.06 s), so the planner
      learned a phantom next word (audible end-of-sentence artefact). `mask_crop_edges.py` -> `*_phones_m.pt`.
- [x] Planners through the UI stack (damped, enhancer 100 %, `eval_planners_stack.py`; Whisper base varies ~±5 pts):
      current FR +1.46 / 45 % EN +1.14 / 31 %; A (art only) FR 50 % EN 25 %; B (art + real prosody) FR +2.72 / 50-56 %,
      EN +3.17 / 25 %; **B2** (B + masked edges + balanced languages, `planner_stageC_zB2.pt`) FR +2.71 / 44 %,
      Frechet 1.45, EN +2.80 / **15.6 %**. Ear: B "so much better", B2 "eliminates the end of sequence issue"
      -> UI planner = B2.
- [~] Connected CVAE (`docs/figures/architecture_cvae.tex`): style VAE (`voice_ae.py` VAE head, `train_voice_ae_real.py`
      VAE=1 FREE, lv head lr 1e-3; first run killed at step 250, RAM logged in `data/vae64_mem.log`), `style_codes.py`,
      planner with style z + Laplace scale head (`planner.py` n_style/n_scale, `segment_noise`; `train_stageC.py` STYLE,
      nll) -> `planner_stageC_sB.pt`. Ablation plan: decomposition (oracle states), data/targets, style, sampling,
      decoder, joint.
- [x] Style VAE (`voice_ae_real_vae64.pt`: KL free bits, unseen score 1.148 vs z64all 1.211), style codes, style
      planner (`planner_stageC_sB.pt`, Laplace head; average code: FR 36 % WER / +3.31, EN 16 % / +3.52 vs B2 43 % / 16 %;
      sampling the prior hurts). Singing: VocalSet (CC BY 4.0) pairs -> `enhancer_sing.pt` (domain 2 = singing; speech
      unchanged 0.641 / 1.052). Short video v4 uses sB + enhancer_sing.
- [x] Identity loss (ECAPA on physics, channel-augmented): no effect, with or without per-voice source knobs (margin
      0.200 vs 0.206 control). Physical knobs (`VSRC=1 EXTRA=3`: per-voice pulse / tilt / aspiration / frication, per-frame
      vq / asp / lung pressure): best reconstruction (1.119-1.125 vs 1.148) but drift buzzier (cpp +3.4 dB vs +2.1).
      A strong two-sided harmonicity guard (cpp=0.5) forced breathiness and degraded everything. Ear (S2S reel
      `data/examples/ae_compare/reel.wav`): enhanced strong-guard (6) and enhanced knobs (7) best -> `knobs3`:
      knobs + two-sided guard, 1.5 dB dead zone, weight 0.15, no identity loss.
