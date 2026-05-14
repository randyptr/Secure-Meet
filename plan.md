# SecureMeet — Implementation Specification Plan

**Version:** 1.0  
**Date:** 2026-05-14  
**Target Platform:** macOS (Apple Silicon M1 Pro) + Docker  
**UI Framework:** Gradio  
**LLM Backend:** Ollama (local)  
**Compute:** CPU-first, MLX-accelerated where stable  

---

## 1. Goals & Non-Goals

### 1.1 Goals
- Build a **fully functional, end-to-end speech pipeline** combining 7+ distinct speech/NLP technologies.
- Deliver an **interactive Gradio web application** that non-technical users can operate for both offline (Mode A) and live-simulated (Mode B) meetings.
- Demonstrate **speaker-attributed intelligence** (summary, personalized reports, RAG Q&A) without cloud APIs.
- Produce a **reproducible Dockerized environment** that runs identically on any Apple Silicon Mac (and degrades gracefully to CPU-only on x86).
- Evaluate the system with **both objective metrics** (EER, DER, WER, ROUGE) and **subjective human judgment** on summary quality and Q&A faithfulness.
- Generate **academic deliverables**: architecture report, results/discussion, and a public source repository with README.

### 1.2 Non-Goals
- **Real-time streaming optimization**: The pipeline processes audio in near-real-time chunks; sub-second latency is not required.
- **Open-set speaker recognition**: The system only recognizes pre-enrolled, closed-set attendees.
- **Platform integration**: No Zoom/Teams/Google Meet SDK integration in this version.
- **Multilingual support**: English-only for the deliverable; architecture will leave extension hooks.
- **Cloud deployment**: The target runtime is local/Docker on M1 Pro, not AWS/GCP.
- **Strict real-time anti-spoofing**: Anti-spoofing runs at admission time on short utterances, not continuously during the meeting.

---

## 2. Architecture Overview

The system follows a **three-phase sequential pipeline** with a shared state store and a Gradio UI layer, plus a pre-meeting **Enrollment** phase.

```
┌───────────────────────────────────────────────────────────────────────────────────────┐
│                                GRADIO UI LAYER                                         │
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────────┐  ┌───────────────────────────┐ │
│  │ Enrollment  │  │  Admission  │  │ Meeting Process  │  │   Intelligence & Output   │ │
│  │   Panel     │  │   Panel     │  │     Panel        │  │         Panel             │ │
│  └─────────────┘  └─────────────┘  └──────────────────┘  └───────────────────────────┘ │
└───────────────────────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          ORCHESTRATION & STATE                              │
│         (Python service layer within Gradio, SQLite, FAISS)                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
       ┌──────────────────────────────┼──────────────────────────────┐
       ▼                              ▼                              ▼
┌─────────────────┐        ┌─────────────────────┐        ┌──────────────────┐
│  PHASE 1        │        │  PHASE 2            │        │  PHASE 3         │
│  ADMISSION      │        │  MEETING PROCESSING │        │  INTELLIGENCE    │
│                 │        │                     │        │                  │
│ Enrollment UI   │        │ VAD                 │        │ LLM (Ollama)     │
│ Anti-spoofing   │        │ Speaker Change Det. │        │ Summary Gen      │
│ Speaker Verify  │        │ ASR (Whisper)       │        │ Personal Reports │
│ Profile DB      │        │ Diarization         │        │ RAG Q&A (FAISS)  │
│                 │        │ Transcript Merge    │        │                  │
│ ─────────────── │        │ ─────────────────── │        │ ──────────────── │
│ Output: Verified│        │ Output: Attributed  │        │ Output: Reports, │
│ Attendee List   │        │ Transcript (JSON)   │        │ Q&A Responses    │
└─────────────────┘        └─────────────────────┘        └──────────────────┘
```

---

## 3. Component Selection & Justification

### 3.1 Stack Summary Table

| Component | Selected Tool | Justification | M1 Pro Constraint |
|---|---|---|---|
| **UI** | Gradio | Native audio input widgets, rapid prototyping, single-file deploy. | Pure Python, ARM-native. |
| **Backend Bridge** | Gradio + Python modules | Gradio's event handlers call Python directly; no separate FastAPI server needed for this scope. | Simplifies Docker image. |
| **Anti-spoofing** | `clovaai/aasist` (GitHub, MIT license) — AASIST model from NAVER Clova AI | State-of-the-art on ASVspoof 2019 LA (EER 0.83%); clear bona-fide vs. spoof decision. Pre-trained weights (~1.3 MB) hosted in repo. | **CPU only** — model is lightweight (~340K params), inference < 100ms on M1 CPU. |
| **Speaker Verification** | `speechbrain/sprec-ecapa-voxceleb` (ECAPA-TDNN) | Proven closed-set accuracy; SpeechBrain has robust MPS/CPU fallback. | MPS (Metal) if available, else CPU. |
| **Speaker Embeddings** | ECAPA-TDNN (same model as verification) | Consistent embedding space for enrollment, verification, and diarization name-mapping. | Shared model reduces memory footprint. |
| **VAD** | `pyannote/vad` (pyannote.audio 3.x) | Part of the same ecosystem as diarization; excellent accuracy. | torch with MPS or CPU. |
| **Speaker Change Detection** | `pyannote/speaker-diarization-3.1` (segmentation model) | pyannote 3.x combines segmentation + clustering; we extract raw segmentation for change points. | torch with MPS or CPU. |
| **ASR** | OpenAI Whisper `medium` (or `base` if CPU too slow) | Word-level timestamps natively; excellent English accuracy. | `whisper` runs on CPU; optionally `mlx-whisper` for 5-10× speedup on M1 if stable. |
| **Diarization** | `pyannote/speaker-diarization-3.1` | End-to-end pipeline: VAD + segmentation + clustering. | torch with MPS or CPU. |
| **LLM** | Ollama serving `gemma3:4b` | Google's latest open model (~3.3 GB). Fully local, no API keys, excellent M1 performance via Ollama's Metal backend. Smaller footprint than llama3.1:8b. | Native M1 acceleration via Ollama. |
| **Embeddings (RAG)** | `sentence-transformers/all-MiniLM-L6-v2` | Fast, high-quality semantic search; runs easily on CPU. | CPU, < 100MB. |
| **Vector Store** | FAISS-CPU | In-memory, no external DB server required; exact search is sufficient for meeting-scale data. | FAISS has ARM64 wheels. |
| **Audio I/O** | `sounddevice` + `soundfile` | Cross-platform microphone capture; WAV/MP3 reading. | CoreAudio native on macOS. |
| **Storage** | SQLite (profiles, logs, transcripts) + JSON files (reports) | Zero-config, single-file database; perfect for Docker portability. | File-based, no daemon. |
| **Logging** | `logging` (stdlib) + `rich` for Gradio callbacks | Structured log levels (DEBUG→ERROR); file + console output; zero extra deps for stdlib path. | — |
| **pyannote Auth** | HuggingFace token (`HF_TOKEN` env var) | pyannote.audio 3.x requires accepted user agreement on HF for model access. | One-time setup per developer. |
| **Container** | Docker (Dockerfile + docker-compose) | Reproducible environment; pins all Python + model dependencies. Docker deferred to final phase (build natively first). | Multi-stage build for ARM64; no NVIDIA dependencies. |

### 3.2 Constraint-Driven Decisions

1. **MLX vs. CPU Fallback**: 
   - **Ollama** will automatically use MLX/Metal for the LLM — this is the highest-value acceleration target.
   - **Whisper**: Start with `openai-whisper` on CPU. If transcription of a 10-minute meeting exceeds ~2 minutes, switch to `mlx-whisper` (Apple's optimized port) for the ASR step.
   - **pyannote / SpeechBrain**: Use `torch` with `MPS` backend if `torch.backends.mps.is_available()`, otherwise CPU. Do not force MLX here to avoid instability.

2. **Docker on M1**:
   - Base image: `python:3.11-slim` (ARM64 native).
   - Ollama runs **outside** the main app container (or in its own service) because it requires native macOS Metal drivers which do not virtualize well inside Docker Desktop. 
   - **Recommended pattern**: `docker-compose.yml` with two services:
     - `app`: Gradio + pipeline (CPU/MPS).
     - `ollama`: Official `ollama/ollama` image (or run Ollama natively on host and point the app to `host.docker.internal:11434`).
   - *Simpler pattern*: Run Ollama natively on macOS host, run the pipeline in Docker, connect via `host.docker.internal`.

3. **Model Size Budget**:
   - Total on-disk models: ~5–6 GB (Whisper medium ~1.5 GB, pyannote ~400 MB, ECAPA ~100 MB, AASIST ~1.3 MB, gemma3:4b ~3.3 GB).
   - M1 Pro unified memory (16–32 GB) can comfortably hold all models simultaneously.

---

## 4. Data Flow Diagrams

### 4.1 Phase 1: Admission Flow

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐     ┌─────────────┐
│   Attendee  │────▶│  Record 5s   │────▶│  Preprocess     │────▶│  Resample   │
│   UI Click  │     │  Audio (mic) │     │  (16kHz, mono)  │     │  16kHz      │
└─────────────┘     └──────────────┘     └─────────────────┘     └──────┬──────┘
                                                                         │
                                    ┌────────────────────────────────────┘
                                    ▼
                           ┌─────────────────┐
                           │  Anti-Spoofing  │
                           │  (AASIST)       │
                           │  ─────────────  │
                           │  Score > τ ?    │
                           └───────┬─────────┘
                                   │
                       ┌───────────┴───────────┐
                       │ Spoofed               │ Bona Fide
                       ▼                       ▼
               ┌───────────────┐      ┌─────────────────┐
               │  REJECT       │      │ Speaker Verify  │
               │  Log attempt  │      │ (ECAPA-TDNN)    │
               └───────────────┘      │ ─────────────── │
                                      │ Cosine Sim > θ? │
                                      └───────┬─────────┘
                                              │
                                  ┌───────────┴───────────┐
                                  │ Deny                  │ Admit
                                  ▼                       ▼
                          ┌───────────────┐      ┌─────────────────┐
                          │ Log + Retry   │      │ Add to Active   │
                          │ (max 3x)      │      │ Attendee List   │
                          └───────────────┘      └─────────────────┘
```

### 4.2 Phase 2: Meeting Processing Flow

```
┌──────────────────┐
│  Input Audio     │
│  (WAV/MP3/mic)   │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  VAD             │
│  (pyannote)      │
│  ──────────────  │
│  Speech segments │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐        ┌──────────────────┐
│  Speaker Change  │        │  ASR (Whisper)   │
│  Detection       │        │  ──────────────  │
│  (pyannote seg)  │        │  Word-level      │
│  Turn boundaries │        │  transcript      │
└────────┬─────────┘        └────────┬─────────┘
         │                           │
         └───────────┬───────────────┘
                     ▼
            ┌──────────────────┐
            │  Diarization     │
            │  (pyannote 3.x)  │
            │  ──────────────  │
            │  SPEAKER_00, 01  │
            └────────┬─────────┘
                     │
                     ▼
            ┌──────────────────┐
            │  Name Mapping    │
            │  (cosine sim vs  │
            │   enrolled embs) │
            │  ──────────────  │
            │  Alice, Bob ...  │
            └────────┬─────────┘
                     │
                     ▼
            ┌──────────────────┐
            │  Merge           │
            │  (align words +  │
            │   speaker labels)│
            └────────┬─────────┘
                     │
                     ▼
            ┌──────────────────┐
            │  Attributed      │
            │  Transcript      │
            │  (JSON)          │
            └──────────────────┘
```

### 4.3 Phase 3: Intelligence Flow

```
┌──────────────────┐
│  Attributed      │
│  Transcript      │
└────────┬─────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│                      LLM PROMPT ENGINE                      │
│  ┌─────────────┐  ┌──────────────────┐  ┌────────────────┐ │
│  │ Sys Prompt 1│  │  Sys Prompt 2    │  │  Sys Prompt 3  │ │
│  │ (Summary)   │  │  (Personal Rep)  │  │  (RAG context) │ │
│  └──────┬──────┘  └────────┬─────────┘  └───────┬────────┘ │
│         │                  │                    │          │
│         ▼                  ▼                    ▼          │
│  ┌─────────────┐  ┌──────────────────┐  ┌────────────────┐ │
│  │ General     │  │  Per-Attendee    │  │  Q&A Response  │ │
│  │ Summary     │  │  Reports (N)     │  │  (grounded)    │ │
│  │ (Markdown)  │  │  (Markdown)      │  │                │ │
│  └─────────────┘  └──────────────────┘  └────────────────┘ │
└─────────────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────┐
│  RAG Vector Index│
│  (FAISS)         │
│  ──────────────  │
│  Chunked utterances
│  + embeddings    │
└──────────────────┘
```

---

## 5. Storage Schema

### 5.1 SQLite Database: `securemeet.db`

#### Table: `speaker_profiles`
Stores enrolled attendees.

```sql
CREATE TABLE speaker_profiles (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    role        TEXT,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    embedding   BLOB  -- 192-dim float32 (ECAPA-TDNN) serialized via numpy.tobytes()
);
```

#### Table: `enrollment_utterances`
Raw utterances used to build the profile (for audit/debug).

```sql
CREATE TABLE enrollment_utterances (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_id      INTEGER REFERENCES speaker_profiles(id),
    audio_path      TEXT NOT NULL,  -- relative path in enrollments/
    embedding       BLOB,
    recorded_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### Table: `admission_log`
Every admission attempt.

```sql
CREATE TABLE admission_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_id      INTEGER REFERENCES speaker_profiles(id),  -- NULL if unknown
    session_id      TEXT NOT NULL,
    audio_path      TEXT,
    anti_spoof_score REAL,
    anti_spoof_pass  BOOLEAN,
    verify_score     REAL,
    verify_pass      BOOLEAN,
    attempted_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

#### Table: `meetings`
Top-level meeting record.

```sql
CREATE TABLE meetings (
    id              TEXT PRIMARY KEY,  -- UUID
    session_name    TEXT,
    mode            TEXT CHECK(mode IN ('pre_recorded', 'live_simulation')),
    audio_path      TEXT,
    status          TEXT CHECK(status IN ('pending', 'processing', 'completed', 'failed')),
    started_at      TIMESTAMP,
    completed_at    TIMESTAMP
);
```

#### Table: `attributed_transcript`
The merged output of Phase 2.

```sql
CREATE TABLE attributed_transcript (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id  TEXT REFERENCES meetings(id),
    speaker     TEXT,
    start_time  REAL,
    end_time    REAL,
    text        TEXT
);
```

### 5.2 File System Layout

```
securemeet/
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── README.md
├── plan.md
├── data/
│   ├── enrollments/              # enrollment audio files
│   ├── meetings/                 # uploaded / simulated meeting audio
│   ├── cache/                    # model cache (mounted volume)
│   ├── logs/                     # rotating log files
│   └── outputs/                  # generated reports, PDFs
│       ├── summaries/
│       ├── personal_reports/
│       └── qa_logs/
├── src/
│   ├── __init__.py
│   ├── config.py                 # paths, thresholds, model names
│   ├── ui.py                     # Gradio interface definition
│   ├── pipeline.py               # orchestration logic
│   ├── models/
│   │   ├── __init__.py
│   │   ├── anti_spoof.py         # AASIST wrapper
│   │   ├── speaker_verify.py     # ECAPA enrollment + verify
│   │   ├── vad.py                # pyannote VAD wrapper
│   │   ├── speaker_change.py     # pyannote segmentation wrapper
│   │   ├── asr.py                # Whisper wrapper (with mlx fallback)
│   │   └── diarization.py        # pyannote diarization + name map
│   ├── intelligence/
│   │   ├── __init__.py
│   │   ├── llm_client.py         # Ollama API client
│   │   ├── prompt_templates.py   # Jinja2 / f-string prompts
│   │   ├── summarizer.py         # general + personal report generation
│   │   └── rag_engine.py         # FAISS index + retrieval
│   ├── db/
│   │   ├── __init__.py
│   │   └── database.py           # SQLite connection & schema
│   └── utils/
│       ├── audio_io.py           # recording, resampling, format conversion
│       ├── logging_setup.py      # structured logger configuration
│       ├── reset.py              # clear DB / indices / outputs for iterative testing
│       └── eval_metrics.py       # EER, DER, WER, ROUGE helpers
└── tests/
    ├── test_admission.py
    ├── test_pipeline.py
    └── test_intelligence.py
```

---

## 6. UI Screen Behavior & User Flows

### 6.1 Global Layout
- **Gradio Blocks** with 4 top-level Tabs: `Enrollment`, `Admission`, `Meeting`, `Intelligence`.
- A persistent **Session Info** bar at the top showing:
  - Current Meeting ID
  - Verified attendee count (`3/5 admitted`)
  - System status (Idle / Enrolling / Admitting / Processing / Completed / Error)

### 6.2 Tab 0: Enrollment Panel

**Purpose:** Pre-register attendees before any meeting. Must be completed before Admission can function.

**Components:**
- `gr.Textbox`: Attendee full name.
- `gr.Textbox`: Role (optional).
- `gr.Audio(source="microphone", type="filepath")`: Record enrollment utterance.
- `gr.Button`: "Record Utterance" — captures one 5-second sample.
- `gr.Dataframe`: Shows recorded utterances for the current enrollee (filename, duration).
- `gr.Button`: "Enroll" — computes average embedding from all utterances, stores profile in DB.
- `gr.Dataframe`: Enrolled speakers list (name, role, utterance count, enrollment date).
- `gr.Button`: "Delete" — remove a speaker profile and its utterances.

**Flow:**
1. User enters name + role → clicks "Record Utterance" 3-5 times.
2. User clicks "Enroll" → ECAPA-TDNN extracts embedding per utterance → averaged into profile → stored in `speaker_profiles` table.
3. Repeat for each expected attendee.
4. Enrolled speakers table updates in real-time.
5. Proceed to Admission tab only when all expected attendees are enrolled.

**Test gate:** Enroll 2-3 speakers, verify profiles exist in SQLite, verify embeddings are 192-dim float32, verify cosine similarity between same-speaker utterances > 0.5 and cross-speaker similarity < 0.3.

### 6.3 Tab 1: Admission Panel

**Components:**
- `gr.Dataframe`: Expected attendees (loaded from `speaker_profiles`).
- `gr.Audio(source="microphone", type="filepath")`: Record button per attendee row.
- `gr.Button`: "Verify" — triggers Phase 1.
- `gr.Textbox` (read-only): Anti-spoofing result (✅ Bona Fide / ❌ Spoofed).
- `gr.Textbox` (read-only): Verification result (✅ Admitted as Alice / ❌ Denied).
- `gr.Button`: "Admin Override — Start Meeting" (bypasses pending admissions).

**Flow:**
1. User selects attendee from table → clicks **Record** → speaks passphrase for 5 seconds.
2. User clicks **Verify**.
3. Backend runs AASIST → if pass, runs ECAPA similarity against all profiles.
4. Result badges update in the dataframe.
5. Repeat for all attendees.
6. Once ready, user clicks **Proceed to Meeting** (enabled only if ≥1 admitted or admin override used).

### 6.4 Tab 2: Meeting Processing Panel

**Components:**
- `gr.Radio`: Select Mode — `Pre-recorded` / `Live Simulation`.
- **Mode A**: `gr.File` (accept `.wav`, `.mp3`) upload.
- **Mode B**: `gr.Audio` playback widget (plays the simulated meeting audio from speakers) + `gr.Button` "Start Live Session".
- `gr.Markdown`: Progress tracker showing:
  ```
  [✓] VAD
  [✓] Speaker Change Detection
  [✓] ASR
  [✓] Diarization
  [✓] Name Mapping
  [✓] Merge
  ```
- `gr.Dataframe`: Live preview of attributed transcript rows as they are produced (updated via `gr.update()` in a loop).
- `gr.Button`: "Process Audio" (disabled while running).

**Flow:**
1. User selects mode and provides audio.
2. Clicks **Process Audio**.
3. Progress tracker updates stage-by-stage.
4. Transcript dataframe populates incrementally.
5. On completion, a **"Go to Intelligence"** button appears.

### 6.5 Tab 3: Intelligence & Outputs Panel

**Sub-tabs within Tab 3:**

#### 3a. General Summary
- `gr.Markdown`: Rendered summary report.
- `gr.Button`: "Download as PDF" (uses `markdown` → `pdf` conversion or simple HTML print).
- `gr.JSON`: Metadata (duration, attendee list, topics).

#### 3b. Personalized Reports
- `gr.Dropdown`: Select attendee (populated from admitted list).
- `gr.Markdown`: Rendered personal report.
- `gr.Button`: "Download PDF".

#### 3c. Q&A Interface
- `gr.Chatbot`: Displays conversation history.
- `gr.Textbox`: User question input.
- `gr.Button`: "Send".
- `gr.Accordion` (per response): **Sources** — shows the top-k retrieved transcript chunks with timestamps.

**Flow:**
1. User switches to Intelligence tab after meeting processing completes.
2. General Summary is pre-generated and displayed immediately.
3. User selects an attendee from dropdown → personal report is generated on-demand (or pre-cached) and displayed.
4. User types a question in Q&A tab → backend retrieves FAISS chunks → sends to Ollama with grounding prompt → answer + sources displayed in Chatbot.

---

## 7. Detailed Implementation Steps (Component-by-Component, Test-Gated)

Each component must pass its **Test Gate** before the next component begins. No component is built until its dependencies are verified working. This ensures compatibility is validated at every step, preventing integration surprises.

---

### Phase 0: Infrastructure (no models, no UI)

**Duration:** ~2 days

| Step | File | Depends On | Test Gate |
|------|------|-----------|-----------|
| **0.1** | `src/config.py` | — | `python -c "from src.config import *"` — all constants resolve, `Path` objects create target dirs |
| **0.2** | `src/utils/logging_setup.py` | config | Run any script with `get_logger(__name__)` — logs appear in console + `data/logs/securemeet.log` with timestamp/level/module |
| **0.3** | `src/db/database.py` | config | `init_db()` creates all 5 tables; `insert_speaker_profile()` + `get_all_speaker_profiles()` round-trips correctly; foreign key constraints enforced |
| **0.4** | `src/utils/audio_io.py` | config | `record_microphone(5, sr=16000)` → saves `.wav`; `load_audio(path)` → mono 16kHz `np.ndarray` of correct shape; `save_audio()` → file readable by `load_audio()` |
| **0.5** | `src/utils/reset.py` | db | `reset_db()` drops + recreates all tables (profiles survive); `clear_session()` removes meeting-specific outputs but keeps speaker profiles |

**Deliverable:** `requirements.txt` with all dependencies installable via pip.

---

### Phase 1: Admission Components (real models, individually tested)

**Duration:** ~4 days

#### 1.1 Anti-Spoofing Wrapper

**File:** `src/models/anti_spoof.py`  
**Depends on:** config, audio_io, logging_setup  
**Source repo:** `https://github.com/clovaai/aasist` (cloned to `pretrained_models/aasist/`)

```python
class AntiSpoofDetector:
    def __init__(self):
        # Loads AASIST model from clovaai/aasist GitHub repo
        # Model: AASIST (340K params, 1.28 MB weights)
        # Input: 64600 samples (~4 sec at 16kHz)
        # Reference EER: 0.83% on ASVspoof 2019 LA eval
    def predict(self, audio: np.ndarray, sr: int) -> tuple[bool, float]:
        # Resamples to 16kHz, extracts 64600-sample segment
        # Returns (is_bona_fide, confidence_score)
        # Score > ANTI_SPOOF_THRESHOLD → bona fide
```

**Setup:** Clone the repo and download pre-trained weights:
```bash
git clone https://github.com/clovaai/aasist pretrained_models/aasist
# Weights are at pretrained_models/aasist/models/weights/AASIST.pth
```

**Test Gate:**
- Run on a known bona fide `.wav` (your own voice) → `is_bona_fide=True`
- Run on a replayed/spoofed `.wav` → `is_bona_fide=False`
- Inference < 100ms on M1 Pro CPU
- Match reference EER: ~0.83% on ASVspoof 2019 LA eval samples

---

#### 1.2 Speaker Verification + Enrollment

**File:** `src/models/speaker_verify.py`  
**Depends on:** config, audio_io, db, logging_setup

```python
class SpeakerVerifier:
    def __init__(self):  # loads speechbrain/sprec-ecapa-voxceleb
    def extract_embedding(self, audio: np.ndarray, sr: int) -> np.ndarray:
        # returns 192-dim float32 embedding
    def enroll(self, name: str, role: str, utterances: list[np.ndarray]) -> int:
        # averages embeddings → stores in speaker_profiles → returns profile_id
    def verify(self, audio: np.ndarray, sr: int) -> tuple[str | None, float, bool]:
        # computes cosine similarity against all enrolled profiles
        # returns (best_match_name, max_similarity, passed_threshold)
```

**Design note — Single Utterance Enrollment:** The system accepts a single full-length utterance per speaker (up to 30 seconds). The embedding is extracted from the entire audio — no chunking or averaging required. This simplifies the enrollment flow while producing a robust voice profile. Existing enrollment data in `Enrolment/` provides 10 speakers with 30-second 16kHz mono WAVs ready for testing.

**Test Gate:**
- `enroll("Alice", "Manager", [utt1, utt2, utt3])` → profile_id returned, embedding stored in DB as 192-dim float32 blob
- Single-utterance `enroll("Alice", "Manager", [utt_30s])` → profile_id returned, works identically
- `verify(alice_audio)` → returns `("Alice", score > 0.5, True)`
- `verify(bob_audio)` → returns `(None, score < 0.25, False)` if Bob not enrolled
- Cross-speaker cosine similarity < 0.3, same-speaker cosine similarity > 0.5

---

#### 1.3 Admission Orchestrator

**File:** `src/pipeline.py` (function: `admit_attendee`)  
**Depends on:** anti_spoof, speaker_verify, db

```python
def admit_attendee(audio_path: str, session_id: str) -> dict:
    # 1. Load audio → 2. Anti-spoof check
    # 3. If bona fide, run verification against all enrolled profiles
    # 4. Log result to admission_log table
    # Returns: {"status": "admitted"|"denied"|"spoofed", "name": str|None, "scores": {...}}
```

**Test Gate:**
- Full flow with bona fide enrolled voice → `{"status": "admitted", "name": "Alice"}`
- Full flow with spoofed audio → `{"status": "spoofed", "name": None}`
- Full flow with unenrolled (but bona fide) voice → `{"status": "denied", "name": None}`
- All attempts logged in `admission_log` table with correct timestamps

---

#### 1.4 Enrollment Tab (Gradio UI)

**File:** `src/ui.py` (new tab component)  
**Depends on:** speaker_verify, db

**Implement** as described in Section 6.2 (Enrollment Panel).

**Test Gate:**
- Launch Gradio → Enrollment tab visible as the first tab
- Record 3 utterances for "Alice" → click Enroll → profile visible in speakers table
- Delete profile → removed from DB, table updates
- Error state: try enrolling with 0 utterances → shows validation error, does not crash

---

#### 1.5 Admission Tab (Gradio UI)

**File:** `src/ui.py` (wired to orchestrator)  
**Depends on:** admission orchestrator (`pipeline.admit_attendee`), db

**Implement** as described in Section 6.3 (Admission Panel).

**Test Gate:**
- Launch Gradio → Admission tab visible with speaker list populated from DB
- Select speaker → record → verify → status badge updates correctly (✅/❌)
- Try verify with no audio recorded → shows error message, does not crash
- Admin Override button → session proceeds even without all attendees admitted

**Phase 1 Complete Checkpoint:** A user can enroll 2-3 speakers, then admit them through the UI with anti-spoofing + verification running on real models.

---

### Phase 2: Meeting Processing Components (real models, individually tested)

**Duration:** ~5 days

#### 2.1 Voice Activity Detection (VAD)

**File:** `src/models/vad.py`  
**Depends on:** config, audio_io

```python
class VAD:
    def __init__(self):  # loads pyannote/segmentation-3.0 (VAD model)
    def detect(self, audio_path: str) -> list[dict]:
        # Returns: [{"start": 0.5, "end": 2.3}, {"start": 3.1, "end": 8.7}, ...]
```

**Test Gate:**
- Run on a meeting `.wav` (>= 1 min) → returns non-empty segment list
- All segments have `start < end`
- No segments overlap
- Segments cover at least some speech regions (visual inspection via waveform)

---

#### 2.2 Automatic Speech Recognition (ASR)

**File:** `src/models/asr.py`  
**Depends on:** config, audio_io

```python
class ASR:
    def __init__(self):
        # loads openai/whisper "medium" (or "base" on first attempt, upgrade if fast enough)
        # If mlx_whisper import succeeds and config.USE_MLX_WHISPER is True, use mlx_whisper
    def transcribe(self, audio_path: str) -> list[dict]:
        # Returns word-level: [{"start": 12.4, "end": 12.7, "text": "I"}, ...]
        # Falls back to segment-level if word timestamps unavailable
```

**Test Gate:**
- Run on a ~1 minute English speech `.wav` → returns list of word/segment entries
- Each entry has `start`, `end`, `text` fields
- Transcription accuracy: spot-check 5 words against audio → all correct
- Time check: 1-minute audio transcribes in < 30 seconds on M1 Pro CPU (target for `medium` model)

---

#### 2.3 Speaker Change Detection

**File:** `src/models/speaker_change.py`  
**Depends on:** config, audio_io, vad (uses VAD segments to narrow search scope)

```python
class SpeakerChangeDetector:
    def __init__(self):  # uses pyannote/speaker-diarization-3.1 segmentation model
    def detect(self, audio_path: str, vad_segments: list[dict]) -> list[float]:
        # Returns: [12.0, 28.5, 45.2, ...] — timestamps where speaker changes occur
```

**Test Gate:**
- Run on a multi-speaker meeting `.wav` → returns at least some change points
- All change points fall within VAD speech segments
- Visual validation: compare with waveform at change points → reasonable boundaries

---

#### 2.4 Diarization + Name Mapping

**File:** `src/models/diarization.py`  
**Depends on:** config, audio_io, db (for enrolled speaker embeddings), speaker_verify (for `extract_embedding`)

```python
class Diarizer:
    def __init__(self):  # loads pyannote/speaker-diarization-3.1 pipeline
    def diarize(self, audio_path: str) -> pyannote.core.Annotation:
        # Returns speaker-labelled segments with SPEAKER_00, SPEAKER_01, etc.
    def name_map(self, annotation, enrolled_profiles: list[dict]) -> list[dict]:
        # For each speaker cluster, extract embedding → cosine sim against enrolled profiles
        # Returns: [{"speaker": "Alice", "start": 12.4, "end": 28.1}, ...]
        # Falls back to "Speaker_A", "Speaker_B" if similarity below NAME_MAP_THRESHOLD
```

**Test Gate:**
- Run on a 2-speaker meeting `.wav` → diarization produces >= 2 speaker labels
- `name_map()` correctly maps each cluster to the closest enrolled profile (when speakers are enrolled)
- Unknown/unenrolled speakers mapped to "Unknown" or "Speaker_A" fallback
- DER check (if ground truth available): manual inspection of a 30-second excerpt

---

#### 2.5 Transcript Merger

**File:** `src/pipeline.py` (function: `merge_transcript`)  
**Depends on:** asr output format, diarization name_map output, db

```python
def merge_transcript(
    asr_words: list[dict],
    name_mapped_segments: list[dict],
    meeting_id: str
) -> list[dict]:
    # Align word timestamps to speaker segments
    # Group consecutive words by same speaker into utterances
    # Insert into attributed_transcript table
    # Returns the JSON format defined in project_overview.md §5.6
```

**Test Gate:**
- Given synthetic ASR + diarization inputs → produces valid JSON matching project_overview spec
- Every ASR word appears in exactly one utterance (no dropped or duplicated words)
- Speaker labels are non-null for every utterance
- Output stored correctly in `attributed_transcript` table (all rows queryable by meeting_id)

---

#### 2.6 Meeting Orchestrator

**File:** `src/pipeline.py` (function: `process_meeting`)  
**Depends on:** vad, asr, speaker_change, diarization, merge, db

```python
def process_meeting(
    audio_path: str,
    meeting_id: str,
    mode: str,
    progress_callback: Callable[[str], None] | None = None
) -> dict:
    # Full Phase 2 pipeline orchestration:
    #   1. VAD ──────────────────────────────────────┐
    #   2. Speaker Change Detection (from VAD) ──────┤
    #   3. Diarization (from VAD + change points) ───┤
    #   4. ASR (parallel to 2+3, independent of them)─┘
    #   5. Name Mapping → 6. Merge → 7. Store in DB
    # Calls progress_callback(stage_name) between each step
    # Returns: {"meeting_id": str, "transcript": list[dict], "status": str}
```

**Test Gate:**
- Run on a 2-3 minute multi-speaker meeting `.wav` with enrolled speakers → completes all 7 stages
- Progress callback fires for each stage with correct stage name
- Final transcript stored in DB with correct speaker names (via name mapping)
- Full pipeline runs in < 5 minutes for 3-minute audio on M1 Pro (target)
- ASR + diarization run in parallel where possible — total time < sequential sum

---

#### 2.7 Meeting Tab (Gradio UI)

**File:** `src/ui.py`  
**Depends on:** meeting orchestrator (`pipeline.process_meeting`), db

**Implement** as described in Section 6.4 (Meeting Processing Panel).

**Test Gate:**
- Mode A: Upload `.wav` → click Process → progress tracker updates per stage → transcript preview visible in dataframe
- Mode B: Click "Start Live Session" → audio plays → processes → transcript appears
- Error state: Process with no audio uploaded → shows validation error
- Error state: Process with no admitted attendees → shows warning, allows continue
- "Go to Intelligence" button appears only after completion

**Phase 2 Complete Checkpoint:** Upload a meeting audio file → full VAD → ASR → Diarization → Merge pipeline runs → speaker-attributed transcript displayed in the UI.

---

### Phase 3: Intelligence Components

**Duration:** ~3 days

#### 3.1 Ollama Client

**File:** `src/intelligence/llm_client.py`  
**Depends on:** config

```python
class LLMClient:
    def __init__(self):
        # Connects to Ollama at config.OLLAMA_BASE_URL
        # Verifies config.OLLAMA_MODEL is available
    def check_health(self) -> bool:
        # Returns True if Ollama is reachable and model is available
        # Raises LLMConnectionError if Ollama unreachable
        # Raises LLMModelNotFoundError if model not pulled (with instructions)
    def generate(self, system_prompt: str, user_prompt: str, temperature: float | None = None) -> str:
        # Calls ollama.chat() — non-streaming for simplicity
```

**Test Gate:**
- `check_health()` returns True when Ollama is running with `gemma3:4b` pulled
- `generate("You are helpful.", "Say hello")` returns non-empty string
- Ollama unreachable → raises `LLMConnectionError` with clear troubleshooting message
- Model not pulled → raises `LLMModelNotFoundError` with `ollama pull` instructions

---

#### 3.2 Prompt Templates

**File:** `src/intelligence/prompt_templates.py`  
**Depends on:** — (functions that take context dicts)

```python
def build_summary_prompt(transcript: str, attendees: list[str], duration: float) -> tuple[str, str]:
    # Returns (system_prompt, user_prompt) for general meeting summary
    # Covers: overview, key decisions, open issues, topic timeline

def build_personal_report_prompt(transcript: str, attendee_name: str) -> tuple[str, str]:
    # Returns (system_prompt, user_prompt) for attendee-specific report
    # Covers: contributions, action items, relevant decisions, follow-up suggestions

def build_rag_qa_prompt(question: str, context_chunks: list[dict]) -> tuple[str, str]:
    # Returns (system_prompt, user_prompt) with retrieved chunks + citation instructions
    # System prompt instructs LLM to cite sources by speaker + timestamp
```

**Test Gate:**
- Call `build_summary_prompt()` with sample transcript → both return values are non-empty strings
- Templates include all required sections (overview, decisions, open issues, etc.)
- RAG prompt includes explicit source citation instruction (so LLM cites transcript chunks)
- Prompt length stays within LLM context window (~8K tokens for gemma3:4b)

---

#### 3.3 Summarizer

**File:** `src/intelligence/summarizer.py`  
**Depends on:** llm_client, prompt_templates, db

```python
def generate_summary(meeting_id: str) -> str:
    # Loads transcript from DB → builds summary prompt → calls LLM → returns markdown
    # Saves output to data/outputs/summaries/{meeting_id}.md

def generate_personal_report(meeting_id: str, attendee_name: str) -> str:
    # Loads transcript from DB → builds personal report prompt → calls LLM → returns markdown
    # Saves output to data/outputs/personal_reports/{meeting_id}_{attendee}.md
```

**Test Gate:**
- `generate_summary()` on a meeting with known transcript → output contains meeting overview, key decisions, open issues (spot-check content against transcript)
- `generate_personal_report("Alice")` → output scoped to Alice's contributions only; action items match transcript
- Both save output to correct paths in `data/outputs/`
- Output is valid markdown (renders correctly in Gradio `gr.Markdown` widget)

---

#### 3.4 RAG Engine

**File:** `src/intelligence/rag_engine.py`  
**Depends on:** llm_client, prompt_templates, db

```python
class RAGEngine:
    def __init__(self):
        # Loads sentence-transformers/all-MiniLM-L6-v2 embedding model

    def build_index(self, meeting_id: str):
        # Chunk transcript utterances (1 utterance = 1 chunk)
        # Embed each chunk with MiniLM → store in FAISS IndexFlatIP
        # Index held in memory, keyed by meeting_id

    def query(self, meeting_id: str, question: str, k: int = 3) -> dict:
        # 1. Embed question → 2. FAISS inner-product search → 3. Retrieve top-k chunks
        # 4. Build RAG QA prompt with chunks + question → 5. LLM generate
        # Returns: {"answer": str, "sources": [{"speaker": str, "time": float, "text": str}, ...]}
```

**Test Gate:**
- `build_index()` on a meeting → no errors, FAISS index populated with correct number of vectors
- `query("What did Alice say about deadlines?")` → answer references Alice's actual transcript utterances
- `query("Where is the Eiffel Tower?")` → answer acknowledges question is outside meeting scope (does not hallucinate)
- Each answer includes at least 1 source citation with timestamp and speaker name

---

#### 3.5 Intelligence Tab (Gradio UI)

**File:** `src/ui.py`  
**Depends on:** summarizer, rag_engine, db

**Implement** as described in Section 6.5 (Intelligence & Outputs Panel).

**Test Gate:**
- General Summary sub-tab: Markdown renders correctly, Download PDF button works
- Personalized Reports sub-tab: Dropdown populated with admitted attendees; selecting one shows their report
- Q&A sub-tab: Type question → answer appears in Chatbot with source accordion (retrieved chunks + timestamps)
- Edge case: Try to view Intelligence tab before any meeting is processed → shows "Process a meeting first" message
- Edge case: Q&A before RAG index built → auto-builds index or shows helpful error message

**Phase 3 Complete Checkpoint:** After meeting processing, the Intelligence tab shows a general summary, per-attendee reports, and a Q&A chatbot that gives grounded, cited answers.

---

### Phase 4: Integration, Evaluation & Polish

**Duration:** ~3-4 days

| Step | Description | Test Gate |
|------|-------------|-----------|
| **4.1** | End-to-end evaluation with concrete data (see §9) | All phases connected; Mode A and Mode B functional on meeting_1.mp3 and meeting_2.mp3 from `Enrolment/Original MP3/` |
| **4.2** | `src/utils/eval_metrics.py`: implement DER (pyannote.metrics against AMI ground truth), WER (jiwer against manual transcripts of 2-3 excerpts), EER (anti-spoofing + speaker verification), ROUGE helpers | Compute metrics; output results as JSON to `data/outputs/eval_results.json` |
| **4.3** | Run AMI evaluation: load `diarizers-community/ami` (ihm, test split: 16 meetings) → diarize each → compute DER | DER reported per meeting + overall average |
| **4.4** | Run anti-spoofing eval: ASVspoof 2019 LA eval set → EER (reference: 0.83% from AASIST paper) | EER value computed and logged |
| **4.5** | Run speaker verification eval: enroll 10 speakers from `Enrolment/` (split: first 15s enroll, last 15s verify) → EER/min-DCF | Metrics computed and logged |
| **4.6** | Manually transcribe 2-3 short excerpts (2 min each) from AMI test meetings for WER baseline | Reference transcripts saved; WER computed against Whisper output |
| **4.7** | PDF export: Markdown → HTML → PDF via `weasyprint` or browser print | Download button in UI produces readable PDF from markdown reports |
| **4.8** | `Dockerfile` + `docker-compose.yml` (deferred — build natively first, containerize at end) | `docker-compose up` builds and runs. App accessible at `localhost:7860`. Ollama connects via `host.docker.internal:11434` |
| **4.9** | `README.md`, `.gitignore`, final documentation | Installation guide, Docker usage, architecture diagram, evaluation results table |
| **4.10** | Record demo video (5-10 min) showing Mode A with meeting_1.mp3 and Mode B | Both modes demonstrated with real audio |
| **4.11** | Write report sections: architecture, results, discussion, limitations, future work | Academic report ready for submission |

**Total estimated duration:** ~17-18 days

---

## 8. Configuration & Thresholds

```python
# src/config.py

# Audio
SAMPLE_RATE = 16000
ENROLLMENT_DURATION = 5.0       # seconds per utterance
ADMISSION_DURATION = 5.0        # seconds
MAX_VERIFY_RETRIES = 3

# Anti-spoofing (clovaai/aasist — official repo, MIT license)
# Clone: git clone https://github.com/clovaai/aasist pretrained_models/aasist
ANTI_SPOOF_MODEL_PATH = Path("./pretrained_models/aasist")
ANTI_SPOOF_WEIGHTS = ANTI_SPOOF_MODEL_PATH / "models/weights/AASIST.pth"
ANTI_SPOOF_NB_SAMP = 64600      # AASIST input: 64600 samples (~4 sec at 16kHz)
ANTI_SPOOF_THRESHOLD = 0.5      # score > threshold = bona fide (raw output sigmoid)

# Speaker Verification
VERIFY_MODEL = "speechbrain/sprec-ecapa-voxceleb"
VERIFY_THRESHOLD = 0.25         # cosine similarity

# ASR
WHISPER_MODEL = "medium"        # or "base" if CPU is too slow
USE_MLX_WHISPER = True          # set False to force CPU whisper

# Diarization
DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
NAME_MAP_THRESHOLD = 0.20       # min cosine sim to map cluster to enrolled profile

# LLM
OLLAMA_BASE_URL = "http://localhost:11434"           # native host (change to host.docker.internal for Docker)
OLLAMA_MODEL = "gemma3:4b"
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 2048

# RAG
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_TYPE = "IndexFlatIP"  # inner product = cosine on normalized vectors
RAG_TOP_K = 3
RAG_CHUNK_SIZE = 1              # 1 utterance per chunk (simplest)

# Logging
LOG_LEVEL = "INFO"              # DEBUG, INFO, WARNING, ERROR
LOG_DIR = DATA_DIR / "logs"
LOG_FILE = LOG_DIR / "securemeet.log"

# HuggingFace Token (for pyannote models + AMI dataset access)
# Set via: export HF_TOKEN=hf_...
# Both pyannote/speaker-diarization-3.1 and diarizers-community/ami require
# accepted user agreement at huggingface.co
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# pyannote Authentication
# Models require accepted user agreement at huggingface.co:
#   - pyannote/speaker-diarization-3.1
#   - pyannote/segmentation-3.0

# Pipeline State Machine
PIPELINE_STATES = ["IDLE", "ENROLLING", "ADMITTING", "PROCESSING", "COMPLETED", "ERROR"]

# Existing Data (pre-collected for testing)
ENROLLMENT_DIR = Path("./Enrolment")                  # 10 speakers, 30s 16kHz mono WAVs
MEETING_AUDIO_DIR = Path("./Enrolment/Original MP3")  # 2 meeting MP3s (~29 min each)

# Paths
DATA_DIR = Path("./data")
CACHE_DIR = DATA_DIR / "cache"
```

---

## 9. Evaluation Strategy

### 9.1 Objective Metrics

| Component | Metric | Data Source | How to Compute |
|---|---|---|---|
| **Anti-spoofing** | EER | ASVspoof 2019 LA eval set | `speechbrain.utils.metrics.EER`; reference EER: 0.83% (AASIST paper) |
| **Speaker Verification** | EER, min-DCF | `Enrolment/*.wav` — 10 speakers, split first 15s for enrollment, last 15s for verification | Cosine similarity matrix; compute `speechbrain.utils.metrics.EER` |
| **VAD** | Precision / Recall | AMI dataset (test split) — ground-truth speech regions from `timestamps_start/end` | Compare pyannote VAD segments against ground-truth speech regions |
| **Diarization** | DER | `diarizers-community/ami` (ihm, test split: 16 meetings) with ground-truth `timestamps_start`, `timestamps_end`, `speakers` | `pyannote.metrics.diarization.DiarizationErrorRate` against reference RTTM derived from dataset |
| **ASR** | WER | Manual transcripts of 2-3 short excerpts (2 min each) from AMI test meetings | `jiwer.wer()` comparing Whisper output against manual reference |
| **Name Mapping** | Accuracy | AMI meetings mapped to enrolled speaker profiles | Fraction of diarization speaker-segments correctly mapped to real name |
| **Summary** | ROUGE-1, ROUGE-L | Generated summary vs. human-written reference summary | `rouge-score` library |
| **RAG Q&A** | Faithfulness | 10 manually curated questions | Subjective rating (1-5) + LLM-as-judge (ask Ollama to rate if answer is supported by sources) |

### 9.2 Subjective Evaluation
- **Human rating of summaries**: 1–5 Likert scale on completeness, coherence, accuracy (you + 1 peer reviewer).
- **Human rating of Q&A**: Rate 10 questions on correctness and grounding.
- **Demo usability**: Time-to-complete admission + processing + summary retrieval.

### 9.3 Test Data Plan

#### Enrollment Data (10 speakers, pre-collected)
Located in `Enrolment/`:
- 10 speakers: amar_patel, anshuman_singh, jay_swain, mon_ray, seth_berger, fernando_diaz, thomas_woodham, neil_mccorrison, phil_calder, wayne_haber
- 30-second 16kHz mono WAV files per speaker
- Used for: speaker verification evaluation (split 50/50) and Phase 1 admission testing

#### Meeting Audio (2 meetings, pre-collected)
Located in `Enrolment/Original MP3/`:
- `meeting_1.mp3` (~29 min, 44.1kHz stereo) — Mode A testing
- `meeting_2.mp3` (~29 min, 44.1kHz stereo) — Mode A testing
- Used for: end-to-end pipeline validation and demo

#### AMI Corpus (diarization, VAD, and name-mapping evaluation)
Via HuggingFace `datasets` library (`diarizers-community/ami`, ihm config):
```python
from datasets import load_dataset
ds = load_dataset("diarizers-community/ami", "ihm")
test_ds = ds["test"]  # 16 meetings
# Features: ['audio', 'timestamps_start', 'timestamps_end', 'speakers']
```
- Individual Headset Microphone (ihm) configuration
- Ground-truth speaker labels and segment timestamps
- Requires `HF_TOKEN` for access (same token as pyannote models)
- 136 train / 18 validation / 16 test meetings
- **Used for:** DER via pyannote.metrics, VAD precision/recall, name-mapping accuracy
- **Limitation:** No text transcripts in this dataset split — WER requires separate manual transcription

#### ASR Evaluation Test Set
- Manually transcribe 2-3 excerpts (2 min each) from AMI test meetings
- Save reference transcripts as `.txt` files in `data/outputs/wav_ref/`
- Compute WER via `jiwer.wer()` comparing Whisper `medium` output against reference

#### Anti-spoofing Evaluation
- ASVspoof 2019 Logical Access (LA) eval set from datashare.ed.ac.uk
- Pre-trained AASIST model from `clovaai/aasist` (reference EER: 0.83%)
- Synthetic spoof samples generated from enrollment audio (replayed/processed variants) for robustness testing

### 9.4 Evaluation Pipeline Script

A dedicated module `src/utils/eval_metrics.py` will:

1. Load AMI test set via `datasets` library with `HF_TOKEN` auth
2. Run VAD on each meeting → compute precision/recall against ground-truth speech regions
3. Run diarization on each meeting → convert to RTTM → compute DER via `pyannote.metrics`
4. Run ASR on manually transcribed excerpts → compute WER via `jiwer`
5. Run anti-spoofing on ASVspoof 2019 LA eval → compute EER
6. Run speaker verification on enrollment data (50/50 split) → compute EER/min-DCF
7. Output all metrics as JSON to `data/outputs/eval_results.json`

```python
# Expected output format
{
    "anti_spoofing": {"eer": 0.042},
    "speaker_verification": {"eer": 0.031, "min_dcf": 0.12},
    "vad": {"precision": 0.94, "recall": 0.91},
    "diarization": {"der": 0.18, "per_meeting": [0.15, 0.22, ...]},
    "asr": {"wer": 0.085},
    "summary_rouge": {"rouge1": 0.42, "rougeL": 0.38},
    "rag_faithfulness": {"avg_score": 4.2, "num_questions": 10}
}
```

---

## 10. Risk Mitigation & Fallbacks

| Risk | Impact | Mitigation |
|---|---|---|
| **pyannote.audio HF token not configured** | **High** | Document `HF_TOKEN` in README and config. Add pre-flight check in app startup: if `pyannote` import fails with auth error, show clear message with link to HF user agreement page at huggingface.co/pyannote. |
| **AASIST model not cloned** | **High** | Pre-trained AASIST weights (~1.3 MB) are in the `clovaai/aasist` GitHub repo. Add pre-flight check: if `ANTI_SPOOF_WEIGHTS` file is missing, log `git clone https://github.com/clovaai/aasist pretrained_models/aasist` instruction. Model is MIT licensed, small, and requires no external dataset downloads for inference. |
| **Ollama model not pulled** | **High** | `LLMClient.check_health()` verifies model availability. If missing, logs `ollama pull gemma3:4b` instruction. UI shows "Ollama not ready" badge. User can pull model manually before using Intelligence tab. |
| **pyannote MPS instability** | High | Force `device="cpu"` for pyannote/SpeechBrain. Set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` env var. Models are small enough for CPU inference on M1 (< 0.5s per inference). |
| **Whisper medium too slow** | Medium | Fallback to `base` model; or enable `mlx-whisper` for M1-native speedup. Add `--whisper-model` CLI flag for user override. |
| **Ollama not accessible in Docker** | High | Docker deferred to Phase 4. Run Ollama natively on macOS host; app connects to `host.docker.internal:11434` or `localhost:11434`. Document both patterns clearly. |
| **Diarization name mapping fails** | Medium | If similarity is below threshold, display generic `Speaker A`, `Speaker B` in UI but still allow meeting to proceed. System logs the mapping confidence for debugging. |
| **FAISS ARM64 wheel missing** | Medium | Use `pip install faiss-cpu` (has ARM64 wheels since 1.7.4). Fallback: `conda install -c conda-forge faiss-cpu` or switch to `chromadb` (pure Python). |
| **AMI dataset requires HF auth** | Medium | Same `HF_TOKEN` as pyannote models. If `load_dataset("diarizers-community/ami")` fails with 401, instruct user to run `huggingface-cli login` or set `HF_TOKEN` env var. |
| **YouTube audio copyright** | Low | No longer needed — replaced by AMI dataset (open academic corpus) and pre-collected local meeting files. |

---

## 11. Deliverables Checklist

- [ ] **Working Application**: Gradio UI with all 4 tabs functional (Enrollment, Admission, Meeting, Intelligence).
- [ ] **Docker Compose Setup** *(Phase 4)*: `docker-compose up` launches the system. App container connects to host Ollama via `host.docker.internal`.
- [ ] **Source Code**: Clean GitHub repo with `README.md`, `requirements.txt`, `.gitignore`.
- [ ] **Evaluation Results**: JSON at `data/outputs/eval_results.json` with DER (AMI test set: 16 meetings), WER (manual transcripts), EER (ASVspoof + speaker verification), ROUGE, RAG faithfulness scores + subjective ratings.
- [ ] **Generated Reports**: Example general summary + 2–3 personalized reports (PDF or Markdown).
- [ ] **Demo Video**: Screen recording of Mode A and Mode B.
- [ ] **Written Report**: Architecture, component selection, results, discussion, limitations, future work.
- [ ] **Presentation Slides**: 10–15 slides covering problem, pipeline, demo, results.

---

*End of Plan — Ready for implementation. Build one component at a time, test each in isolation before moving to the next.*
