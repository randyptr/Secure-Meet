import os
import torch
import numpy as np

from pyannote.audio.pipelines import SpeakerDiarization

from src.config import DIARIZATION_MODEL, NAME_MAP_THRESHOLD, SAMPLE_RATE, DATA_DIR
from src.db.database import get_all_speaker_profiles
from src.utils.audio_io import load_audio
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class Diarizer:
    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        auth_token = os.environ.get("HF_TOKEN", True)
        self.pipeline = SpeakerDiarization.from_pretrained(
            DIARIZATION_MODEL,
            token=auth_token,
        )
        # Store embeddings from last diarization for name_map()
        self._last_embeddings = {}
        logger.info("pyannote 4 diarization loaded on %s", device)

    def diarize(self, audio_path, num_speakers=None):
        audio = load_audio(audio_path, sr=SAMPLE_RATE)
        waveform = torch.from_numpy(audio[None, :])
        kwargs = {}
        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers
        output = self.pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE}, **kwargs)

        # pyannote 4 returns DiarizeOutput with speaker_diarization + speaker_embeddings
        annotation = getattr(output, "speaker_diarization", output)

        # Keep pyannote's wespeaker embeddings (256-dim, one per speaker)
        self._last_embeddings = {}
        embeddings = getattr(output, "speaker_embeddings", None)
        if embeddings is not None:
            labels = annotation.labels()
            for i, label in enumerate(labels):
                self._last_embeddings[label] = embeddings[i]
            logger.info("Stored %d speaker embeddings (dim=%d)", len(labels), embeddings.shape[1])

        segments = []
        for segment, _, speaker in annotation.itertracks(yield_label=True):
            segments.append({
                "speaker": speaker,
                "start": segment.start,
                "end": segment.end,
            })
        return segments

    def name_map(self, audio_path, segments):
        profiles = get_all_speaker_profiles()
        if not profiles:
            return [{"speaker": s["speaker"], "start": s["start"], "end": s["end"]} for s in segments]

        # Use pyannote's own embeddings directly — no re-extraction needed
        result = []
        for s in segments:
            label = s["speaker"]
            best_name = label

            if label in self._last_embeddings:
                emb = self._last_embeddings[label]
                emb = emb / (np.linalg.norm(emb) + 1e-8)

                best_sim = -1
                for profile in profiles:
                    stored_emb = np.frombuffer(profile["embedding"], dtype=np.float32)
                    stored_emb = stored_emb / (np.linalg.norm(stored_emb) + 1e-8)
                    sim = float(np.dot(emb, stored_emb))
                    if sim > best_sim and sim > NAME_MAP_THRESHOLD:
                        best_sim = sim
                        best_name = profile["name"]

            result.append({"speaker": best_name, "start": s["start"], "end": s["end"]})
        return result
