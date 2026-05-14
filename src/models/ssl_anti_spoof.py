"""SSL-based Anti-Spoofing wrapper using wav2vec XLSR + AASIST"""
import numpy as np
import torch

from src.config import SAMPLE_RATE, ANTI_SPOOF_THRESHOLD
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class SSLAntiSpoofDetector:
    def __init__(self, weights_path="ssl_antispoofing/Best_LA_model_for_DF.pth"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        from src.models.ssl_model_def import Model

        class Args:
            pass
        args = Args()

        self.model = Model(args, self.device).to(self.device)

        import os
        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location=self.device, weights_only=False)
            if any(k.startswith('module.') for k in state.keys()):
                state = {k.replace('module.', ''): v for k, v in state.items()}
            self.model.load_state_dict(state, strict=False)
            logger.info("SSL Anti-Spoofing loaded on %s (%s)", self.device, os.path.basename(weights_path))
        else:
            logger.warning("SSL weights not found at %s", weights_path)

        self.model.eval()

    def predict(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[bool, float]:
        if sr != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        # Use ~4 seconds of audio
        max_len = 16000 * 4
        if len(audio) > max_len:
            start = (len(audio) - max_len) // 2
            audio = audio[start:start + max_len]
        elif len(audio) < 16000:
            audio = np.pad(audio, (0, 16000 - len(audio)))

        x = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(x)
            score = torch.softmax(output, dim=1)[0, 1].item()

        is_bona_fide = score > ANTI_SPOOF_THRESHOLD
        return is_bona_fide, score
