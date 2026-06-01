"""Anti-spoofing / deepfake voice detection using DF_Arena_1B.

Model: Speech-Arena-2025/DF_Arena_1B_V_1
Universal antispoofing model (1B params) trained on speech, singing,
and environmental deepfake data.
Output: bonafide score (0.0-1.0), higher = more likely real.
"""
import numpy as np

from src.config import SAMPLE_RATE, ANTI_SPOOF_THRESHOLD
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

DEEPFAKE_MODEL = "Speech-Arena-2025/DF_Arena_1B_V_1"


def _pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class AntiSpoofDetector:
    """Deepfake voice detector using DF_Arena_1B."""

    def __init__(self):
        from transformers import pipeline

        self.device = _pick_device()
        self.pipe = pipeline(
            "antispoofing",
            model=DEEPFAKE_MODEL,
            trust_remote_code=True,
            device=self.device,
        )

        logger.info("Deepfake voice detector loaded on %s (%s)", self.device, DEEPFAKE_MODEL)

    def predict(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[bool, float]:
        """Predict whether audio is bonafide or spoofed.

        Returns:
            (is_bona_fide, score): score is bonafide probability (0.0-1.0)
        """
        # Resample to 16kHz if needed
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        audio = audio.astype(np.float32)

        result = self.pipe(audio)
        score_real = result["all_scores"]["bonafide"]

        is_bona_fide = score_real > ANTI_SPOOF_THRESHOLD
        return is_bona_fide, score_real
