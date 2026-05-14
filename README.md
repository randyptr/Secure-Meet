# SecureMeet — Secure Intelligent Meeting Room System

End-to-end speech processing pipeline that secures, transcribes, and intelligently analyzes multi-speaker meeting audio.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set HuggingFace token (required for pyannote models)
export HF_TOKEN=hf_your_token_here

# 3. Start Ollama for LLM features (optional — Intelligence tab needs it)
ollama pull gemma3:4b
ollama serve

# 4. Launch the app
python3 server.py
# Open http://localhost:7860
```

## Architecture

```
Enrollment → Admission → Meeting Processing → Intelligence
    │            │               │                  │
    │    Anti-spoof + Verify     │           LLM Summary
    │                            │           Personal Reports
    ECAPA-TDNN         VAD→ASR→Diarize→Merge    RAG Q&A
```

## Pipeline Components

| Phase | Component | Model |
|-------|-----------|-------|
| Admission | Anti-Spoofing | wav2vec2 XLSR-300m + AASIST (SSL) |
| Admission | Speaker Verification | `speechbrain/spkrec-ecapa-voxceleb` (ECAPA-TDNN) |
| Meeting | VAD | `pyannote/segmentation-3.0` |
| Meeting | ASR | `openai/whisper` medium |
| Meeting | Diarization | `pyannote/speaker-diarization-3.1` |
| Meeting | Name Mapping | ECAPA-TDNN cosine similarity |
| Intelligence | LLM | `gemma3:4b` via Ollama |
| Intelligence | RAG | `sentence-transformers/all-MiniLM-L6-v2` + FAISS |

## Project Structure

```
secure-meet/
├── server.py                # FastAPI backend (all API routes)
├── static/
│   └── index.html           # Frontend UI (4 tabs, vanilla HTML/JS)
├── ssl_antispoofing/        # SSL anti-spoofing model weights
│   ├── Best_LA_model_for_DF.pth
│   ├── LA_model.pth
│   ├── SSL_Anti-spoofing/   # Original model code
│   └── eval/                # Test samples for evaluation
├── Enrolment/               # Pre-collected enrollment audio
│   ├── enrollment_*.wav     # 10 speakers, 30s 16kHz mono
│   └── Original MP3/        # Meeting audio for testing
├── src/
│   ├── config.py
│   ├── pipeline.py
│   ├── models/
│   │   ├── ssl_anti_spoof.py      # SSL XLSR + AASIST wrapper
│   │   ├── ssl_model_def.py       # Model architecture definition
│   │   ├── speaker_verify.py      # ECAPA enrollment + verification
│   │   ├── vad.py                 # pyannote VAD
│   │   ├── asr.py                 # Whisper ASR
│   │   ├── speaker_change.py      # Turn boundary detection
│   │   └── diarization.py         # pyannote diarization + name mapping
│   ├── intelligence/
│   │   ├── llm_client.py
│   │   ├── prompt_templates.py
│   │   ├── summarizer.py
│   │   └── rag_engine.py
│   ├── db/
│   │   └── database.py            # SQLite schema + CRUD
│   └── utils/
│       ├── audio_io.py
│       ├── logging_setup.py
│       ├── reset.py
│       ├── eval_metrics.py
│       └── pdf_export.py
├── data/                    # Runtime data (DB, logs, outputs)
├── plan.md                  # Detailed implementation plan
├── notes.md                 # Development notes and findings
└── project_overview.md      # Original project specification
```

## UI Tabs

| Tab | Function |
|-----|----------|
| **Enrollment** | Upload/record voice samples → enroll speakers with ECAPA-TDNN embeddings |
| **Admission** | Upload/record voice → anti-spoofing check → speaker verification → admit/deny |
| **Meeting** | Upload/record meeting audio → full pipeline: VAD → ASR → Diarization → Merge → speaker-attributed transcript |
| **Intelligence** | Generate meeting summaries, per-attendee reports, and RAG-based Q&A via Ollama |

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/api/health` | Health check |
| POST | `/api/enroll` | Save utterance for a speaker |
| POST | `/api/enroll/commit` | Finalize enrollment (extract embedding) |
| GET | `/api/profiles` | List enrolled speakers |
| DELETE | `/api/profiles/{id}` | Delete a speaker profile |
| POST | `/api/admit` | Run anti-spoofing + verification |
| POST | `/api/meeting/process` | Run full meeting pipeline |
| GET | `/api/meeting/{id}/transcript` | Get transcript for a meeting |
| POST | `/api/intelligence/summary` | Generate meeting summary |
| POST | `/api/intelligence/report` | Generate personal report |
| POST | `/api/intelligence/qa` | RAG-based Q&A |

## Evaluation

```bash
export HF_TOKEN=hf_your_token
python -m src.utils.eval_metrics
```

Results saved to `data/outputs/eval_results.json`:

| Metric | Value |
|--------|-------|
| Speaker Verification EER | 0.00 (11 speakers, same-mean 0.85, cross-mean 0.15) |
| Diarization DER | 34.4% mean on AMI (ihm, 2 meetings, 120s excerpts) |
| Anti-spoofing | Model loads, domain mismatch on eval samples (see notes.md) |

## Notes

- Built for macOS Apple Silicon M1 Pro
- All models run on CPU (no GPU required)
- Anti-spoofing models show strong domain mismatch — effective on ASVspoof benchmark but do not generalize to unseen spoofing methods
- See `notes.md` for development log, findings, and limitations
- See `plan.md` for the full implementation roadmap
