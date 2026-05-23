"""WavLM-based anti-spoofing wrapper (usen007/wavlm-spoof-detector)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModel

from src.config import SAMPLE_RATE, ANTI_SPOOF_THRESHOLD
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

HF_REPO = "usen007/wavlm-spoof-detector"


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class _WavLMBinaryClassifier(nn.Module):
    def __init__(self, encoder_name: str, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name, use_safetensors=True)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, input_values):
        h = self.encoder(input_values=input_values).last_hidden_state
        pooled = self.dropout(h.mean(dim=1))
        return self.classifier(pooled).squeeze(-1)


class WavLMAntiSpoofDetector:
    def __init__(self, repo_id: str = HF_REPO):
        from huggingface_hub import hf_hub_download
        import json, os

        self.device = _pick_device()
        cfg_path = hf_hub_download(repo_id, "config.json")
        with open(cfg_path) as f:
            cfg = json.load(f)
        encoder_name = cfg.get("encoder_name", "microsoft/wavlm-base")
        dropout = float(cfg.get("dropout", 0.1))

        self.model = _WavLMBinaryClassifier(encoder_name, dropout=dropout)
        weights_path = hf_hub_download(repo_id, "model.safetensors")
        from safetensors.torch import load_file
        state = load_file(weights_path)
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device).eval()

        self.fe = AutoFeatureExtractor.from_pretrained(repo_id)
        logger.info("WavLM anti-spoof loaded on %s (%s)", self.device, repo_id)

    def predict(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[bool, float]:
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=16000)

        inputs = self.fe(audio.astype(np.float32), sampling_rate=16000,
                         return_tensors="pt", padding=False)
        x = inputs["input_values"].to(self.device).float()
        with torch.no_grad():
            logit = self.model(x)
            p_spoof = torch.sigmoid(logit).item()

        bona_fide_score = 1.0 - p_spoof
        is_bona_fide = bona_fide_score > ANTI_SPOOF_THRESHOLD
        return is_bona_fide, bona_fide_score
