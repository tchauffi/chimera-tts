"""Whisper's log-likelihood of a reference transcript given audio (teacher forcing): a smooth intelligibility score.

nll(asr, audio16k, text, language) -> mean negative log-probability per token (lower = Whisper finds the text more probable).
"""
import ctranslate2
import numpy as np
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer

_TOK = {}


def _tokenizer(asr, language):
    if language not in _TOK:
        _TOK[language] = Tokenizer(asr.hf_tokenizer, asr.model.is_multilingual, task="transcribe", language=language)
    return _TOK[language]


def nll(asr, audio, text, language="fr"):
    tok = _tokenizer(asr, language)
    feats = asr.feature_extractor(audio.astype(np.float32))
    n_frames = min(feats.shape[1] // 2, 1500)  # encoder frames (2 mel frames each) covering the audio
    seg = pad_or_trim(feats, asr.feature_extractor.nb_max_frames)
    sv = ctranslate2.StorageView.from_array(np.ascontiguousarray(np.expand_dims(seg, 0)))
    enc = asr.model.encode(sv, to_cpu=False)
    tokens = [t for t in tok.encode(" " + text.strip()) if t < tok.eot]
    start = list(tok.sot_sequence) + [tok.no_timestamps]
    res = asr.model.align(enc, start, [tokens], [n_frames])[0]
    p = np.clip(np.array(res.text_token_probs, dtype=np.float64), 1e-6, 1.0)
    return float(-np.log(p).mean()), len(tokens)
