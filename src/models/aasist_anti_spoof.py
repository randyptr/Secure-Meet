"""AASIST anti-spoofing wrapper (raw-waveform graph-attention model)."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.config import SAMPLE_RATE, ANTI_SPOOF_THRESHOLD, AASIST_CONFIG, AASIST_WEIGHTS
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class AASISTAntiSpoofDetector:
    def __init__(self, config_path: str | Path = AASIST_CONFIG, weights_path: str | Path = AASIST_WEIGHTS):
        from aasist.AASIST import Model

        self.device = _pick_device()

        with open(config_path, "r") as f:
            cfg = json.load(f)
        self.nb_samp = int(cfg["model_config"]["nb_samp"])

        self.model = Model(cfg["model_config"]).to(self.device)

        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location=self.device)
            if any(k.startswith("module.") for k in state.keys()):
                state = {k.replace("module.", ""): v for k, v in state.items()}
            self.model.load_state_dict(state)
            logger.info("AASIST loaded on %s (%s)", self.device, os.path.basename(str(weights_path)))
        else:
            logger.warning("AASIST weights not found at %s", weights_path)

        self.model.eval()

    def predict(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[bool, float]:
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        if len(audio) > self.nb_samp:
            start = (len(audio) - self.nb_samp) // 2
            audio = audio[start:start + self.nb_samp]
        elif len(audio) < self.nb_samp:
            audio = np.pad(audio, (0, self.nb_samp - len(audio)))

        x = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, pred = self.model(x)
            score = torch.softmax(pred, dim=1)[0, 1].item()

        is_bona_fide = score > ANTI_SPOOF_THRESHOLD
        return is_bona_fide, score
