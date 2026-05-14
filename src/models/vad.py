import os
import torch
from pyannote.audio import Model
from pyannote.audio.pipelines import VoiceActivityDetection

from src.config import SAMPLE_RATE, DATA_DIR
from src.utils.audio_io import load_audio
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class VAD:
    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        auth_token = os.environ.get("HF_TOKEN", True)
        self.model = Model.from_pretrained(
            "pyannote/segmentation-3.0",
            use_auth_token=auth_token,
        ).to(device)
        self.pipeline = VoiceActivityDetection(segmentation=self.model)
        self.pipeline.instantiate({
            "min_duration_on": 0.3,
            "min_duration_off": 0.5,
        })
        logger.info("pyannote VAD loaded on %s", device)

    def detect(self, audio_path):
        audio = load_audio(audio_path, sr=SAMPLE_RATE)
        waveform = torch.from_numpy(audio[None, :]).to(self.device)
        output = self.pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE})
        segments = []
        for segment, _, _ in output.itertracks(yield_label=True):
            segments.append({"start": segment.start, "end": segment.end})
        return segments
