import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────
DATA_DIR = Path("./data")
CACHE_DIR = DATA_DIR / "cache"

# ── Audio ──────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
ENROLLMENT_DURATION = 5.0       # seconds per utterance
ADMISSION_DURATION = 5.0        # seconds
MAX_VERIFY_RETRIES = 3

# ── Anti-spoofing (AASIST raw-waveform) ────────────────────────────
AASIST_CONFIG = Path("./aasist/AASIST.conf")
AASIST_WEIGHTS = Path("./aasist/weights/AASIST.pth")
ANTI_SPOOF_THRESHOLD = 0.5      # softmax(bona_fide) > threshold = bona fide

# ── Speaker Verification (wespeaker — same model pyannote 4 uses) ──
VERIFY_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"
VERIFY_THRESHOLD = 0.30         # cosine similarity (wespeaker 256-dim)

# ── ASR ────────────────────────────────────────────────────────────
WHISPER_MODEL = "large-v3"      # or "medium" for faster, "base" for fastest
USE_MLX_WHISPER = True          # set False to force CPU whisper

# ── Diarization ────────────────────────────────────────────────────
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
NAME_MAP_THRESHOLD = 0.20       # min cosine sim to map cluster to enrolled profile

# ── LLM ────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "gemma3:4b"
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 2048

# ── RAG ────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_TYPE = "IndexFlatIP"
RAG_TOP_K = 3
RAG_CHUNK_SIZE = 1

# ── Logging ────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_DIR = DATA_DIR / "logs"
LOG_FILE = LOG_DIR / "securemeet.log"

# ── HuggingFace Token ──────────────────────────────────────────────
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# ── Pipeline State Machine ─────────────────────────────────────────
PIPELINE_STATES = ["IDLE", "ENROLLING", "ADMITTING", "PROCESSING", "COMPLETED", "ERROR"]

# ── Existing Data (pre-collected for testing) ──────────────────────
ENROLLMENT_DIR = Path("./Enrolment")
MEETING_AUDIO_DIR = Path("./Enrolment/Original MP3")
