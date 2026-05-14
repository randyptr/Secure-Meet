# SecureMeet — Secure Intelligent Meeting Room System
### Project Specification · Speech Processing Course · MSc Linguistic Data Science

---

## 1. Overview

**SecureMeet** is a simulated end-to-end pipeline that demonstrates how a physically deployed meeting room could be secured, transcribed, and intelligently analyzed using state-of-the-art speech and NLP technologies.

Rather than integrating into existing conferencing platforms (Zoom, Google Meet), the system is built as a **self-contained simulation environment**: audio recordings with multiple speakers act as the meeting input, and a full pipeline processes them through security, transcription, and intelligence layers to produce actionable outputs.

This simulation approach deliberately decouples the research contribution — the pipeline design and its components — from platform-specific engineering constraints, making the system portable, reproducible, and extensible to real meeting room hardware in future work.

### Core Objectives

- Demonstrate a **multi-technology speech pipeline** combining at least five distinct speech processing technologies.
- Produce a **fully operational application** with a clean UI that a non-technical user can interact with.
- Show that speaker-attributed, intelligent analysis of meeting audio is feasible **without cloud platform integration**.
- Lay the architectural groundwork for **real-world deployment** in a physical meeting room.

### Technologies Used

| Technology | Role in System |
|---|---|
| Anti-spoofing | Detect synthetic or replayed voice at admission |
| Speaker Verification | Confirm identity against enrolled voice profiles |
| Voice Activity Detection (VAD) | Segment speech from silence in meeting audio |
| Speaker Change Detection | Detect turn boundaries between speakers |
| Speaker Diarization | Label audio segments with speaker identities |
| Automatic Speech Recognition (ASR) | Transcribe speech to text per speaker |
| Large Language Model (LLM) | Generate summaries, reports, and Q&A responses |

---

## 2. Simulation Design

### Why Simulation?

Integrating into Google Meet or Zoom requires resolving OAuth flows, real-time audio stream APIs, platform-specific SDKs, and latency constraints. These engineering challenges would dominate the project timeline and detract from the core research contribution: **the speech pipeline itself**.

The simulation replaces live platform audio with pre-recorded or locally recorded multi-speaker audio files. All downstream pipeline components are identical to what a real deployment would use — only the audio ingestion step differs.

### Simulation Modes

The system supports two simulation modes:

**Mode A — Pre-recorded session**
Upload a multi-speaker audio file (WAV or MP3). The system treats this as a completed meeting and runs the full intelligence pipeline on it. Useful for testing and evaluation with known ground truth.

**Mode B — Live simulation**
Attendees join one by one through the app UI, speak their passphrase into the microphone, and are admitted or denied. Once all admitted, a pre-recorded meeting audio plays through the pipeline in near-real-time, simulating a live session. This mode is the primary demo mode.

### Future Extension Path

The simulation is explicitly designed with a real-world extension path. The audio ingestion module is abstracted behind an interface; replacing it with a room microphone array or a conferencing SDK audio hook requires no changes to any downstream component.

---

## 3. System Architecture

The system is divided into three sequential phases, each with a distinct set of responsibilities.

```
┌─────────────────────────────────────────────────────────────┐
│  PHASE 1 — ADMISSION                                        │
│  Anti-spoofing → Speaker Verification → Admit / Deny        │
└─────────────────────────┬───────────────────────────────────┘
                          │ Verified attendee list
┌─────────────────────────▼───────────────────────────────────┐
│  PHASE 2 — MEETING PROCESSING                               │
│  VAD → Speaker Change Detection → ASR + Diarization         │
│                   → Attributed Transcript                   │
└─────────────────────────┬───────────────────────────────────┘
                          │ Speaker-labelled transcript
┌─────────────────────────▼───────────────────────────────────┐
│  PHASE 3 — INTELLIGENCE & OUTPUTS                           │
│  LLM → General Summary                                      │
│      → Personalized Reports (per attendee)                  │
│      → RAG-based Q&A Interface                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. Phase 1 — Admission

### 4.1 Purpose

Before the meeting begins, each attendee must authenticate using their voice. The admission phase acts as the **security gate**: only pre-enrolled, verified, non-spoofed voices are permitted to join. The system maintains a closed set of registered attendees; no open-set or unknown-speaker recognition is attempted.

### 4.2 Enrollment (Pre-meeting Setup)

Before the system can verify anyone, each expected attendee must be enrolled:

1. The attendee speaks 3–5 enrollment utterances (e.g., a fixed passphrase or free speech).
2. A speaker embedding is extracted from each utterance using a pre-trained speaker encoder (e.g., ECAPA-TDNN or X-vector model).
3. The embeddings are averaged into a single **voice profile** and stored in the Speaker Profile Database alongside the attendee's name and meeting role.

Enrollment is a one-time step per attendee and can be done ahead of the meeting day.

### 4.3 Anti-spoofing

When an attendee presents their voice for admission, the audio is first passed through an **anti-spoofing classifier** before any identity check occurs. The classifier determines whether the input is:

- **Bona fide** — genuine live human speech.
- **Spoofed** — a replay attack (recorded audio played back) or a synthetic voice (TTS-generated or voice-converted audio).

If the anti-spoofing model flags the input as spoofed, the session is immediately rejected and the attempt is logged. No identity check is performed on a flagged input.

**Recommended model:** AASIST (Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks) or RawNet2, both pre-trained on the ASVspoof dataset.

### 4.4 Speaker Verification

If the anti-spoofing check passes, the verified live speech is passed to the **speaker verification module**:

1. A speaker embedding is extracted from the admission utterance.
2. The embedding is compared against all profiles in the closed-set Speaker Profile Database using cosine similarity.
3. The best match is identified. If the similarity score exceeds a predefined threshold, the attendee is **admitted** and their verified identity is added to the active attendee list.
4. If no match exceeds the threshold, the attendee is **denied**. They may retry up to a configurable number of times.

**Recommended model:** SpeechBrain ECAPA-TDNN, pre-trained on VoxCeleb.

### 4.5 Admission Outputs

- A **verified attendee list**: names and speaker IDs of all admitted participants.
- An **admission log**: timestamps, scores, and pass/fail status for each attempt.
- The meeting proceeds only once all expected attendees have been processed (admitted or explicitly denied by an admin override).

---

## 5. Phase 2 — Meeting Processing

### 5.1 Purpose

Once the meeting audio is available (either uploaded or recorded from the live simulation), the processing phase transforms raw audio into a **structured, speaker-attributed transcript**. This is the core speech processing stage of the system.

### 5.2 Voice Activity Detection (VAD)

The raw audio is first segmented using a VAD model to identify **speech-active regions**, removing silence, background noise, and non-speech intervals. VAD output is a sequence of time-stamped speech segments passed to downstream components.

**Recommended model:** Silero VAD or pyannote VAD.

### 5.3 Speaker Change Detection

Within the speech-active segments, a **speaker change detector** identifies the precise boundaries where one speaker stops and another begins. This is distinct from full diarization: it finds *where* turns happen without yet assigning *who* is speaking. These turn boundaries are used to pre-segment the audio before diarization, improving accuracy.

**Recommended model:** pyannote speaker-change model.

### 5.4 Automatic Speech Recognition (ASR)

Each speech segment (after VAD and segmentation) is passed through an **ASR model** to produce a text transcript with word-level timestamps. The timestamps are critical: they allow the ASR output to be aligned with the diarization output in the merge step.

**Recommended model:** OpenAI Whisper (medium or large-v3), which provides word-level timestamps natively.

### 5.5 Speaker Diarization

In parallel with ASR (or sequentially), **speaker diarization** assigns a speaker label to each speech segment, answering the question "who spoke when?" Diarization uses speaker embeddings to cluster segments by identity.

The diarization output is then **cross-referenced with the verified attendee list from Phase 1**: rather than anonymous `SPEAKER_00`, `SPEAKER_01` labels, the system can attempt to map diarization clusters to real names by comparing cluster embeddings to the enrolled voice profiles.

**Recommended model:** pyannote.audio 3.x pipeline (includes VAD, segmentation, and clustering).

### 5.6 Transcript Merging

The ASR transcript (text + word timestamps) and the diarization output (speaker labels + time spans) are aligned to produce an **attributed transcript**: a structured, time-ordered document where every utterance is tagged with the speaker's real name, start time, and end time.

**Output format (JSON):**
```json
[
  {
    "speaker": "Alice",
    "start": 12.4,
    "end": 28.1,
    "text": "I think we should move the deadline to the end of the month."
  },
  {
    "speaker": "Bob",
    "start": 28.6,
    "end": 35.0,
    "text": "Agreed. We also need to loop in the design team before then."
  }
]
```

This attributed transcript is the single input to Phase 3.

---

## 6. Phase 3 — Intelligence & Outputs

### 6.1 Purpose

The attributed transcript is passed to an **LLM reasoning core** with carefully engineered prompts to generate three distinct outputs: a general meeting summary, a personalized report for each attendee, and a RAG-based Q&A interface.

### 6.2 LLM Reasoning Core

The full attributed transcript is provided as context to the LLM. The system uses the **Anthropic Claude API** (or equivalent) for generation tasks. All three output types share the same transcript context but use different system prompts tailored to each task.

The LLM is not used for any speech processing task — it operates purely on the text output of the speech pipeline.

### 6.3 General Summary Report

A single meeting-level document generated for all attendees. Includes:

- **Meeting overview** — date, duration, verified attendees, topics discussed.
- **Key decisions** — a bulleted list of decisions made during the meeting.
- **Open issues** — items raised but not resolved.
- **Topic timeline** — a chronological breakdown of discussion topics with approximate timestamps.
- **Conversation dynamics** *(optional extension)* — speaking time per attendee, number of turns, any notable patterns.

### 6.4 Personalized Reports

A separate report generated for each verified attendee. The LLM is prompted with the full transcript and the specific attendee's name, and asked to produce a report from that person's perspective. Includes:

- **Your contributions** — a summary of what this attendee said and proposed.
- **Your action items** — tasks assigned to or volunteered by this attendee, with any mentioned deadlines.
- **Decisions that affect you** — meeting outcomes relevant to this attendee's role or workstream.
- **Follow-up suggestions** — LLM-generated recommendations for what this attendee should do next.

Each personalized report is generated independently and scoped to that attendee's context.

### 6.5 RAG-based Q&A Interface

A conversational interface that allows any verified attendee to ask natural-language questions about the meeting. The system uses a **Retrieval-Augmented Generation (RAG)** approach:

1. The attributed transcript is chunked (by utterance or by time window) and embedded using a sentence embedding model.
2. Chunks are stored in an in-memory vector index (e.g., FAISS or ChromaDB).
3. When a question is submitted, the top-k most relevant transcript chunks are retrieved.
4. The retrieved chunks and the question are passed to the LLM, which generates a grounded, cited answer.

This ensures answers are always traceable to specific moments in the transcript, rather than hallucinated by the LLM.

**Example queries the system handles:**
- *"What did Alice say about the Q3 budget?"*
- *"Were there any unresolved disagreements?"*
- *"Who volunteered to contact the design team?"*
- *"What was decided about the project deadline?"*

---

## 7. Application Interface

The system is delivered as a **web application** (e.g., built with Streamlit or Gradio for rapid development, or a lightweight React + FastAPI stack for a more polished result). The UI has three main screens:

### Screen 1 — Admission Panel
- Displays the list of expected attendees.
- For each attendee: a "Verify" button that triggers microphone recording.
- Real-time display of anti-spoofing result and verification score.
- Status badges: Admitted / Denied / Pending.
- An admin override to begin the meeting regardless of pending verifications.

### Screen 2 — Meeting Processing Panel
- Audio upload widget (Mode A) or a "Start live session" button (Mode B).
- A progress tracker showing pipeline stages: VAD → Speaker Change Detection → ASR → Diarization → Merge.
- Live preview of the attributed transcript as it is built.

### Screen 3 — Outputs Panel
- **General Summary tab** — rendered markdown report, downloadable as PDF.
- **Personalized Reports tab** — dropdown to select attendee, renders their personal report.
- **Q&A tab** — chat interface for querying the meeting. Input field, send button, answers displayed with source citations from the transcript.

---

## 8. Proposed Tech Stack

| Component | Tool / Library |
|---|---|
| Anti-spoofing | AASIST / RawNet2 (pre-trained, ASVspoof) |
| Speaker verification | SpeechBrain ECAPA-TDNN (VoxCeleb) |
| VAD | pyannote VAD / Silero VAD |
| Speaker change detection | pyannote speaker-change |
| ASR | OpenAI Whisper (large-v3) |
| Speaker diarization | pyannote.audio 3.x |
| LLM | Anthropic Claude API (claude-sonnet) |
| Embeddings / RAG | sentence-transformers + FAISS |
| Backend | Python, FastAPI |
| Frontend | Streamlit or React |
| Audio handling | librosa, soundfile, PyAudio |

---

## 9. Evaluation Plan

Each pipeline component is evaluated independently and the system is evaluated end-to-end.

| Component | Metric |
|---|---|
| Anti-spoofing | Equal Error Rate (EER) on ASVspoof eval set |
| Speaker verification | EER, min-DCF on closed-set test |
| VAD | Precision / Recall on speech segments |
| Diarization | Diarization Error Rate (DER) |
| ASR | Word Error Rate (WER) |
| Speaker name mapping | Speaker assignment accuracy |
| LLM summary quality | ROUGE, human evaluation rubric |
| RAG Q&A | Answer relevance, faithfulness to transcript |

A small **end-to-end test set** of 3–5 simulated meeting recordings (with known ground-truth transcripts and speaker labels) will be used to evaluate the full pipeline.

---

## 10. Project Milestones

| Milestone | Deliverable |
|---|---|
| M1 — Enrollment & Admission | Anti-spoofing + verification working; admission UI complete |
| M2 — Speech Pipeline | VAD, ASR, diarization, and transcript merge working end-to-end |
| M3 — Intelligence Layer | LLM summary and personalized reports generating correctly |
| M4 — RAG Q&A | Vector index built; Q&A interface functional |
| M5 — Integration & Demo | Full pipeline connected; both simulation modes working |
| M6 — Evaluation | Per-component and end-to-end metrics collected and reported |

---

## 11. Limitations & Scope Boundaries

- **Closed-set only**: the system does not handle unknown speakers. All attendees must be pre-enrolled.
- **Simulated audio**: the system does not integrate with Zoom, Teams, or Google Meet in this version.
- **Language**: the system targets English-language meetings. Multilingual support is a future extension.
- **Real-time**: the system is not optimized for strict real-time latency. Processing may take seconds to minutes depending on meeting length and hardware.
- **Speaker name mapping**: mapping diarization clusters to real names relies on voice similarity to enrolled profiles and may degrade with poor recording conditions.

---

## 12. Future Extensions

- Replace the simulated audio input with a **physical room microphone array** (e.g., ReSpeaker USB array).
- Add **real-time streaming** mode using Whisper streaming and pyannote online diarization.
- Extend to **multilingual meetings** with automatic language detection and per-speaker language assignment.
- Add **prosodic analysis** (speaking rate, energy, pitch) to generate engagement metrics per attendee.
- Integrate **speaker characterization** (estimated age, gender, speaking style) to enrich reports.
- Build a **post-meeting voice briefing**: TTS-generated audio summary delivered to each attendee.

---

*SecureMeet — Speech Processing Project · MSc Linguistic Data Science*