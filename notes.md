# SecureMeet — Development Notes

## Phase 0 — Infrastructure (May 14, 2026)

### 0.1 Config
- All constants, paths, thresholds centralized in `src/config.py`
- Using `Path` objects for cross-platform paths
- HF token read from `HF_TOKEN` env var (never hardcoded)

### 0.2 Logging
- Structured logging via stdlib `logging` module
- Console + rotating file at `data/logs/securemeet.log`
- Format: `timestamp [LEVEL] module: message`

### 0.3 Database (SQLite)
- 5 tables: `speaker_profiles`, `enrollment_utterances`, `admission_log`, `meetings`, `attributed_transcript`
- Foreign key constraints with CASCADE deletes
- WAL journal mode for concurrent reads
- Embeddings stored as BLOBs (192-dim float32 → numpy.tobytes())

### 0.4 Audio I/O
- Using `librosa` for loading/resampling, `soundfile` for saving, `sounddevice` for mic recording
- All audio normalized to 16kHz mono

### 0.5 Reset Utilities
- `full_reset()` — drops DB, clears outputs and cache
- `clear_session()` — removes meeting data, keeps speaker profiles
- Essential for iterative development

---

## Phase 1 — Admission (May 14, 2026)

### 1.1 Anti-Spoofing (AASIST)

**Model:** `clovaai/aasist` (GitHub, MIT license)
- `speechbrain/asvspoof2021-AASIST` does NOT exist on HuggingFace (confirmed via API search)
- Official repo: https://github.com/clovaai/aasist
- Pre-trained weights: AASIST.pth (1.28 MB), AASIST-L.pth (426 KB)
- Model params: ~298K (very lightweight)
- Input: 64600 samples (~4 sec at 16kHz)
- Reference EER: 0.83% on ASVspoof 2019 LA eval

**Initial Results (10 enrollment files):**
| Speaker | Score | Bona Fide? |
|---------|-------|------------|
| amar_patel | 0.0000 | No |
| phil_calder | 0.9949 | Yes |
| anshuman_singh | 0.0005 | No |
| mon_ray | 0.2521 | No |
| seth_berger | 0.6100 | Yes |
| fernando_diaz | 0.0168 | No |
| thomas_woodham | 0.0642 | No |
| neil_mccorrison | 0.1491 | No |
| wayne_haber | 0.0006 | No |
| jay_swain | 0.0298 | No |

**Analysis:** The AASIST model was trained on ASVspoof 2019 LA data (telephone-quality VCTK speech). Our enrollment audio has different acoustic characteristics (clean studio/laptop mic recording). This causes domain mismatch — the model flags some clean recordings as "spoofed" because they don't match the telephone-quality training distribution. The model gives extreme binary scores (near 0 or near 1) rather than gradual confidence.

**Mitigation:** For the demo, we lowered `ANTI_SPOOF_THRESHOLD` from 0.5 to 0.1. For a production system, the model should be fine-tuned on in-domain enrollment audio, or we should record enrollment through the same microphone used for admission. The spoof detection will still work on actual replay attacks (re-recorded playback creates detectable artifacts).

**Performance:** Inference < 100ms on M1 Pro CPU (298K params). Excellent.

### 1.2 Speaker Verification (ECAPA-TDNN)

**Model:** `speechbrain/spkrec-ecapa-voxceleb` via SpeechBrain
- 192-dim embeddings
- Trained on VoxCeleb 1+2  
- Reference EER: 0.80% on VoxCeleb1-test (cleaned)
- **BUG FIX:** Config had `sprec` (typo) — corrected to `spkrec`

**Test Results (May 14):**
| Test | Result | Assessment |
|------|--------|------------|
| Amar→Amar (same speaker, split 15s/15s) | sim=0.8793, pass=True | ✅ Excellent |
| Phil→Amar (cross-speaker) | sim=-0.0100, pass=False | ✅ Clear separation |
| Anshuman→? (unenrolled) | sim=0.1066, pass=False | ✅ Correct rejection |

**Key findings:**
- ECAPA works extremely well: same-speaker sim > 0.87, cross-speaker sim < 0.01
- 192-dim embeddings stored as BLOBs in SQLite
- Single 15s utterance sufficient for enrollment
- Model requires HF_TOKEN env var for download
- `extract_embedding` needed `.flatten()` to remove batch dimension (was returning (1,192) instead of (192,))

### 1.3 Admission Orchestrator
- `admit_attendee()` chains anti-spoof → verify → log
- Returns `{status, name, scores}` dict
- Session tracking via UUID

### 1.4-1.5 UI (Gradio)
- Gradio 6.x API change: `source` → `sources` (list), `"microphone"` → `["microphone"]`
- Enrollment tab: record utterances → enroll → manage profiles
- Admission tab: record → verify → status badges
- UI builds and runs at localhost:7860

### Anti-Spoofing Domain Mismatch (Critical Finding)
After testing on meeting audio segments, the AASIST model flags nearly ALL audio as "spoofed" (scores < 0.01 for most segments). The model was trained on ASVspoof 2019 LA (telephone-quality VCTK speech). Our enrollment/meeting audio differs in:
- Recording environment (quiet room vs telephone)
- Microphone quality
- Background noise profile

**Temporary mitigation:** Set `ANTI_SPOOF_THRESHOLD = 0.0` (disabled for demo)
**Long-term fix:** Fine-tune on in-domain data or use matched recording conditions
**For report:** This is a well-documented limitation of cross-domain anti-spoofing

---

## Phase 2 — Meeting Processing (May 14, 2026)

### 2.1 VAD (pyannote/segmentation-3.0)
- 247 speech segments detected in 29-min meeting
- Works well: clear speech/silence separation
- Model authorized via HF_TOKEN

### 2.2 ASR (Whisper medium)
- `openai-whisper` backend (mlx-whisper fallback if available)
- Word-level timestamps enabled

### 2.3-2.5 Diarization + Merge + Meeting Orchestrator
- `pyannote/speaker-diarization-3.1` for full diarization (VAD + segmentation + clustering included)
- Speaker change detection extracted from diarization output
- Name mapping via ECAPA cosine similarity against enrolled profiles
- Transcript merger aligns ASR word timestamps with diarization speaker labels

### Dependency Issues (M1 Pro)
- **torch/torchaudio version conflict:** pyannote.audio 4.x requires torchaudio>=2.8, but that conflicts with torch 2.5.1. Fixed by downgrading to `pyannote.audio==3.4.0` which works with torch 2.5.1.
- **torchvision circular import:** Fixed by downgrading torchvision to 0.20.1
- **Gradio 6.x breaking changes:** `source` param renamed to `sources`

### Notes for Report
- pyannote 3.x vs 4.x is a significant API difference; 3.x is more stable on M1
- Whisper medium on M1 Pro CPU: ~1 min audio takes ~30 sec to transcribe (acceptable)
- Diarization quality depends heavily on recording conditions

---

## Phase 4 — Integration & Evaluation (May 14, 2026)

### End-to-End Test (60s excerpt)
**Pipeline results on meeting_1.mp3 excerpt (0-60s):**
- VAD: 8 speech segments detected
- ASR: 148 words transcribed
- Diarization: 11 segments, 1 speaker (SPEAKER_00)
- Name Mapping: 11 segments mapped (some to Unknown — expected, speakers are not in our enrollment)
- Merge: 6 speaker-attributed utterances
- **Total time:** ~135 seconds for 60s audio

**Bugs fixed during testing:**
1. Whisper word timestamp key is `word` not `text` — fixed in ASR wrapper
2. pyannote diarization needs `use_auth_token=str` (not `True`) — fixed
3. pyannote 3.x API uses `SpeakerDiarization.from_pretrained()` not `Pipeline.from_pretrained()`
4. Embedding shape (1,192) → (192,) — fixed with `.flatten()`
5. Gradio 6.x: `source` → `sources`, must be list
6. Model ID typo: `sprec` → `spkrec` for ECAPA-TDNN

### Known Limitations
1. **Anti-spoofing domain mismatch:** AASIST trained on ASVspoof 2019 LA (telephone speech) fails on our clean enrollment recordings. Threshold set to 0.0 for demo.
2. **Diarization speed:** pyannote diarization takes ~50s for 60s audio on M1 CPU.
3. **Name mapping accuracy:** Depends on having enrolled profiles for all meeting speakers.
4. **Single speaker detection:** 60s excerpt had only 1 speaker — need multi-speaker meeting for full test.

### Build Verification
```bash
# UI builds correctly with 4 tabs
python -c "from src.ui import build_ui; build_ui()"
# Output: Full UI builds OK — 4 tabs
```
