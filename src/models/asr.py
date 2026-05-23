import os

import numpy as np
import torch

from src.config import WHISPER_MODEL, USE_MLX_WHISPER, SAMPLE_RATE, DATA_DIR
from src.utils.audio_io import load_audio
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class ASR:
    def __init__(self):
        if USE_MLX_WHISPER:
            try:
                import mlx_whisper
                self.backend = "mlx"
                self.model = mlx_whisper
                logger.info("ASR using mlx-whisper (%s)", WHISPER_MODEL)
                return
            except ImportError:
                logger.info("mlx-whisper not found, falling back to openai-whisper")

        import whisper
        self.backend = "openai"
        self.model = whisper.load_model(WHISPER_MODEL)
        logger.info("ASR using openai-whisper (%s)", WHISPER_MODEL)

    def transcribe(self, audio_path):
        if self.backend == "mlx":
            import mlx_whisper
            mlx_model = f"mlx-community/whisper-{WHISPER_MODEL}-mlx"
            result = mlx_whisper.transcribe(
                audio_path,
                path_or_hf_repo=mlx_model,
                word_timestamps=True,
                language="en",
            )
            segments = result.get("segments", [])
            words = []
            for seg in segments:
                seg_words = seg.get("words", [])
                if seg_words:
                    for w in seg_words:
                        text = w.get("word", w.get("text", "")).strip()
                        if text:
                            words.append({
                                "start": float(w.get("start", 0)),
                                "end": float(w.get("end", 0)),
                                "text": text,
                            })
                else:
                    text = seg.get("text", "").strip()
                    if text:
                        words.append({"start": seg["start"], "end": seg["end"], "text": text})
            return words

        audio = load_audio(audio_path, sr=SAMPLE_RATE)
        result = self.model.transcribe(audio, word_timestamps=True, language="en")
        words = []
        for seg in result.get("segments", []):
            seg_words = seg.get("words", [])
            if seg_words:
                for w in seg_words:
                    text = w.get("word", "").strip()
                    if text:
                        words.append({
                            "start": float(w.get("start", 0)),
                            "end": float(w.get("end", w.get("start", 0) + 0.1)),
                            "text": text,
                        })
            else:
                text = seg.get("text", "").strip()
                if text:
                    words.append({
                        "start": seg["start"],
                        "end": seg["end"],
                        "text": text,
                    })
        return words
