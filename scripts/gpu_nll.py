"""Batched Whisper teacher-forced NLL on the GPU (HF transformers, fp16). Same quantity as whisper_nll.py, ~100x faster in bulk."""
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


class GpuNll:
    def __init__(self, name="openai/whisper-small", language="french", device="cuda"):
        self.dev = device
        self.proc = WhisperProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()
        self.tok = self.proc.tokenizer
        self.tok.set_prefix_tokens(language=language, task="transcribe", predict_timestamps=False)
        self.n_prefix = len(self.tok.prefix_tokens)

    @torch.inference_mode()
    def __call__(self, audios, texts, batch=32):
        """audios: list of 16 kHz float arrays; texts: list of reference strings. Returns mean NLL per token for each pair."""
        out = []
        for i in range(0, len(audios), batch):
            a, t = audios[i:i + batch], texts[i:i + batch]
            feats = self.proc.feature_extractor([x.astype(np.float32) for x in a], sampling_rate=16000, return_tensors="pt").input_features.to(self.dev, torch.float16)
            ids = self.tok([" " + s.strip() for s in t], padding=True, return_tensors="pt")
            labels = ids.input_ids.to(self.dev)
            mask = ids.attention_mask.to(self.dev)
            logits = self.model(input_features=feats, decoder_input_ids=labels[:, :-1]).logits.float()
            logp = torch.log_softmax(logits, -1).gather(-1, labels[:, 1:, None])[..., 0]  # [B, L-1]
            tgt_mask = mask[:, 1:].clone().float()
            tgt_mask[:, : self.n_prefix - 1] = 0  # the prefix tokens are given, not predicted
            n_valid = mask.sum(1)  # tokens incl. prefix and EOS
            for b in range(labels.shape[0]):
                tgt_mask[b, n_valid[b] - 2] = 0  # drop EOS (the CTranslate2 scorer scored text tokens only)
            out += list((-(logp * tgt_mask).sum(1) / tgt_mask.sum(1).clamp_min(1)).cpu().numpy())
        return out
