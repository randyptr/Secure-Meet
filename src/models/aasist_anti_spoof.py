"""Anti-spoofing / deepfake voice detection using wav2vec2 classifier.

Model: garystafford/wav2vec2-deepfake-voice-detector
Based on: wav2vec2-xls-r-300m fine-tuned for deepfake audio classification
Output: 0=real, 1=fake
"""
import numpy as np
import torch

from src.config import SAMPLE_RATE, ANTI_SPOOF_THRESHOLD
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

DEEPFAKE_MODEL = "garystafford/wav2vec2-deepfake-voice-detector"
FEATURE_EXTRACTOR_MODEL = "facebook/wav2vec2-xls-r-300m"


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class AASISTAntiSpoofDetector:
    """Deepfake voice detector using wav2vec2-xlsr fine-tuned classifier."""

    def __init__(self):
        from transformers import AutoModelForAudioClassification, Wav2Vec2FeatureExtractor

        self.device = _pick_device()

        self.model = AutoModelForAudioClassification.from_pretrained(
            DEEPFAKE_MODEL
        ).eval().to(self.device)

        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            FEATURE_EXTRACTOR_MODEL
        )

        logger.info("Deepfake voice detector loaded on %s (%s)", self.device, DEEPFAKE_MODEL)

    def predict(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[bool, float]:
        """Predict whether audio is bonafide or spoofed.

        Returns:
            (is_bona_fide, score): score is probability of being real (0.0-1.0)
        """
        # Resample to 16kHz if needed
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        audio = audio.astype(np.float32)

        # Extract features
        inputs = self.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt", padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            # id2label: 0=real, 1=fake
            score_real = probs[0, 0].item()

        is_bona_fide = score_real > ANTI_SPOOF_THRESHOLD
        return is_bona_fide, score_real
