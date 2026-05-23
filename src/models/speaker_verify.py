import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier

from src.config import (
    VERIFY_MODEL,
    VERIFY_THRESHOLD,
    SAMPLE_RATE,
    DATA_DIR,
)
from src.db.database import (
    insert_speaker_profile,
    get_all_speaker_profiles,
    delete_speaker_profile,
)
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class SpeakerVerifier:
    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.classifier = EncoderClassifier.from_hparams(
            source=VERIFY_MODEL,
            run_opts={"device": device},
            savedir=str(DATA_DIR / "cache" / "ecapa"),
        )
        self.device = device
        logger.info("ECAPA-TDNN loaded on %s (%s)", device, VERIFY_MODEL)

    def extract_embedding(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        if sr != SAMPLE_RATE:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
        audio = audio.astype(np.float32)
        tensor = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self.classifier.encode_batch(tensor)
        emb = embedding.cpu().numpy().flatten()
        return emb

    def enroll(self, name: str, role: str, utterances: list[np.ndarray]) -> int:
        embeddings = []
        for utt in utterances:
            emb = self.extract_embedding(utt)
            embeddings.append(emb)
        avg_embedding = np.mean(embeddings, axis=0)
        embedding_blob = avg_embedding.astype(np.float32).tobytes()
        profile_id = insert_speaker_profile(name, role, embedding_blob)
        logger.info("Enrolled %s (role=%s, profile_id=%d, emb_dim=%d)", name, role, profile_id, len(avg_embedding))
        return profile_id

    def verify(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[str | None, float, bool]:
        emb = self.extract_embedding(audio, sr)
        emb = emb / (np.linalg.norm(emb) + 1e-8)

        profiles = get_all_speaker_profiles()
        if not profiles:
            return None, 0.0, False

        best_name = None
        best_sim = -1.0
        for profile in profiles:
            stored_emb = np.frombuffer(profile["embedding"], dtype=np.float32)
            stored_emb = stored_emb / (np.linalg.norm(stored_emb) + 1e-8)
            sim = float(np.dot(emb, stored_emb))
            if sim > best_sim:
                best_sim = sim
                best_name = profile["name"]

        passed = best_sim > VERIFY_THRESHOLD
        if not passed:
            best_name = None

        return best_name, best_sim, passed
