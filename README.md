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
    ECAPA-TDNN         ASR→Diarize→Assign       RAG Q&A
```

### Meeting Pipeline: Old vs Current

**Old flow** (still in codebase, unused):
```
VAD → ASR (per segment) → SpeakerChangeDetector → merge_transcript()
```
Rule-based speaker change detection with segment-level ASR. Less accurate due to limited Whisper context and heuristic-based turn detection.

**Current flow** (active):
```
ASR (full audio) → Diarization (pyannote) → _assign_speaker() per word
```
Full-audio ASR gives Whisper better context for transcription. Neural diarization model handles "who spoke when" with higher accuracy, especially for overlapping speech and fast turn-taking. Each word is assigned a speaker based on diarization timestamps.

## Pipeline Components

| Phase | Component | Model |
|-------|-----------|-------|
| Admission | Anti-Spoofing | `garystafford/wav2vec2-deepfake-voice-detector` (wav2vec2-xls-r-300m fine-tuned) |
| Admission | Speaker Verification | `speechbrain/spkrec-ecapa-voxceleb` (ECAPA-TDNN, 192-dim) |
| Meeting | VAD | `pyannote/segmentation-3.0` (old flow only) |
| Meeting | ASR | `openai/whisper` medium (MLX-accelerated on Apple Silicon) |
| Meeting | Diarization | `pyannote/speaker-diarization-3.1` |
| Meeting | Name Mapping | ECAPA-TDNN cosine similarity |
| Intelligence | LLM | `gemma3:4b` via Ollama |
| Intelligence | RAG | `sentence-transformers/all-MiniLM-L6-v2` + FAISS (speaker-aware retrieval) |

## Project Structure

```
secure-meet/
├── server.py                # FastAPI backend (all API routes)
├── static/
│   └── index.html           # Frontend UI (4 tabs, vanilla HTML/JS)
├── Enrolment/               # Pre-collected enrollment audio
│   ├── enrollment_*.wav     # 10 speakers, 30s 16kHz mono
│   └── Original MP3/        # Meeting audio for testing
├── src/
│   ├── config.py
│   ├── pipeline.py
│   ├── models/
│   │   ├── deepfake_detector.py    # wav2vec2 deepfake voice detector
│   │   ├── speaker_verify.py      # ECAPA-TDNN enrollment + verification
│   │   ├── vad.py                 # pyannote VAD (old flow)
│   │   ├── asr.py                 # Whisper ASR (MLX / CPU)
│   │   ├── speaker_change.py      # Turn boundary detection (old flow)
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
| **Meeting** | Upload/record/local path → full pipeline with SSE progress streaming → speaker-attributed transcript. Browse previous meetings from dropdown |
| **Intelligence** | Select any meeting from dropdown → view transcript → generate summaries, per-attendee reports, and speaker-aware RAG Q&A via Ollama. Markdown rendering for all AI outputs |

## API Endpoints

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/api/health` | Health check |
| POST | `/api/enroll` | Save utterance for a speaker |
| POST | `/api/enroll/commit` | Finalize enrollment (extract embedding) |
| GET | `/api/profiles` | List enrolled speakers |
| DELETE | `/api/profiles/{id}` | Delete a speaker profile |
| POST | `/api/admit` | Run anti-spoofing + verification |
| POST | `/api/meeting/process` | Run full meeting pipeline (SSE streaming) |
| POST | `/api/meeting/process-path` | Process from local file path (no upload) |
| GET | `/api/meetings` | List all meetings |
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
- Whisper uses MLX acceleration on Apple Silicon (falls back to CPU)
- Anti-spoofing uses `garystafford/wav2vec2-deepfake-voice-detector` — successfully detects AI-cloned voices (86-93% fake) while passing real voice (93% real). Does not cover presentation/replay attacks, but clone detection is the priority for online meetings
- RAG Q&A uses speaker-aware retrieval: when a question mentions a speaker name, chunks are filtered to that speaker before semantic search
- Meeting processing streams real-time progress via SSE (Server-Sent Events) with heartbeat keep-alive
- All anti-spoofing models are cached at `~/.cache/huggingface/hub/`
- See `notes.md` for development log, findings, and limitations
- See `plan.md` for the full implementation roadmap
