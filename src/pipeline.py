import tempfile
import uuid

from src.config import SAMPLE_RATE, MAX_VERIFY_RETRIES
from src.db.database import (
    create_meeting,
    update_meeting_status,
    insert_transcript_utterance,
    get_transcript_for_meeting,
    insert_admission_log,
    get_all_speaker_profiles,
)
from src.models.aasist_anti_spoof import AASISTAntiSpoofDetector as AntiSpoofDetector
from src.models.speaker_verify import SpeakerVerifier
from src.models.vad import VAD
from src.models.asr import ASR
from src.models.speaker_change import SpeakerChangeDetector
from src.models.diarization import Diarizer
from src.utils.audio_io import load_audio, save_audio
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

_anti_spoof = None
_verifier = None
_vad = None
_asr = None
_diarizer = None


def _get_detector():
    global _anti_spoof
    if _anti_spoof is None:
        _anti_spoof = AntiSpoofDetector()
    return _anti_spoof


def _get_verifier():
    global _verifier
    if _verifier is None:
        _verifier = SpeakerVerifier()
    return _verifier


def _get_vad():
    global _vad
    if _vad is None:
        _vad = VAD()
    return _vad


def _get_asr():
    global _asr
    if _asr is None:
        _asr = ASR()
    return _asr


def _get_diarizer():
    global _diarizer
    if _diarizer is None:
        _diarizer = Diarizer()
    return _diarizer


def admit_attendee(audio_path, session_id=None):
    if session_id is None:
        session_id = get_session_id()
    detector = _get_detector()
    verifier = _get_verifier()

    audio = load_audio(audio_path)

    is_bona_fide, anti_spoof_score = detector.predict(audio)
    if not is_bona_fide:
        insert_admission_log(None, session_id, str(audio_path), anti_spoof_score, False, None, None)
        return {"status": "spoofed", "name": None, "scores": {"anti_spoof": anti_spoof_score}}

    best_name, verify_score, verify_pass = verifier.verify(audio)
    pid = None
    if verify_pass and best_name:
        profiles = get_all_speaker_profiles()
        matched = next((p for p in profiles if p["name"] == best_name), None)
        pid = matched["id"] if matched else None

    insert_admission_log(pid, session_id, str(audio_path), anti_spoof_score, True, verify_score, verify_pass)

    if verify_pass:
        return {"status": "admitted", "name": best_name, "scores": {"anti_spoof": anti_spoof_score, "verify": verify_score}}
    return {"status": "denied", "name": None, "scores": {"anti_spoof": anti_spoof_score, "verify": verify_score}}


def get_session_id():
    return str(uuid.uuid4())[:8]


def merge_transcript(asr_words, name_mapped_segments):
    if not asr_words or not name_mapped_segments:
        return []

    result = []
    seg_idx = 0
    current_speaker = None
    current_text = []
    current_start = None

    for word in asr_words:
        w_start = word.get("start", 0)
        w_end = word.get("end", w_start + 0.1)
        w_text = word.get("text", "").strip()

        while seg_idx < len(name_mapped_segments) and w_start >= name_mapped_segments[seg_idx]["end"]:
            seg_idx += 1

        if seg_idx < len(name_mapped_segments) and w_start >= name_mapped_segments[seg_idx]["start"]:
            speaker = name_mapped_segments[seg_idx]["speaker"]
        else:
            speaker = "Unknown"

        if speaker != current_speaker:
            if current_speaker is not None and current_text:
                result.append({
                    "speaker": current_speaker,
                    "start": current_start,
                    "end": current_start + len(" ".join(current_text)) * 0.3,
                    "text": " ".join(current_text),
                })
            current_speaker = speaker
            current_text = [w_text] if w_text else []
            current_start = w_start
        else:
            if w_text:
                current_text.append(w_text)

    if current_speaker is not None and current_text:
        result.append({
            "speaker": current_speaker,
            "start": current_start,
            "end": current_start + len(" ".join(current_text)) * 0.3,
            "text": " ".join(current_text),
        })

    return result


MERGE_GAP = 0.5       # merge same-speaker diar segments with gaps < this
MIN_SEG_DURATION = 0.3  # skip segments shorter than this
PAD_SECONDS = 0.1      # padding around each segment for Whisper context


def _merge_same_speaker(diar_segs, gap=MERGE_GAP):
    """Merge consecutive segments from the same speaker if gap < threshold."""
    if not diar_segs:
        return []
    segs = sorted(diar_segs, key=lambda s: s["start"])
    merged = [dict(segs[0])]
    for s in segs[1:]:
        prev = merged[-1]
        if s["speaker"] == prev["speaker"] and (s["start"] - prev["end"]) < gap:
            prev["end"] = max(prev["end"], s["end"])
        else:
            merged.append(dict(s))
    return merged


def _transcribe_chunk(asr, audio_chunk):
    """Transcribe a numpy audio chunk via temp file."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
        save_audio(f.name, audio_chunk, sr=SAMPLE_RATE)
        words = asr.transcribe(f.name)
    return words


def _segment_transcribe(audio_path, report, num_speakers=None):
    """Segment-based: diarize → merge → transcribe per segment → name map."""
    import numpy as np
    audio = load_audio(str(audio_path), sr=SAMPLE_RATE)
    audio_duration = len(audio) / SAMPLE_RATE

    # 1. Diarization
    diarizer = _get_diarizer()
    diar_segments = diarizer.diarize(str(audio_path), num_speakers=num_speakers)
    report(f"Diarization ✓ ({len(diar_segments)} segments)")

    # 2. Merge consecutive same-speaker segments
    merged = _merge_same_speaker(diar_segments)
    report(f"Merge ✓ ({len(diar_segments)} raw → {len(merged)} merged)")

    # 3. Name map (uses diarization embeddings)
    mapped = diarizer.name_map(str(audio_path), merged)
    # Build label→name lookup from mapped segments
    label_to_name = {}
    for orig, named in zip(merged, mapped):
        label_to_name[orig["speaker"]] = named["speaker"]
    report(f"Name Mapping ✓")

    # 4. Transcribe each segment
    asr = _get_asr()
    transcript = []
    current_speaker = None
    current_text = []
    current_start = None
    current_end = None

    for seg in merged:
        seg_dur = seg["end"] - seg["start"]
        if seg_dur < MIN_SEG_DURATION:
            continue

        start_sec = max(0, seg["start"] - PAD_SECONDS)
        end_sec = min(audio_duration, seg["end"] + PAD_SECONDS)
        start_sample = int(start_sec * SAMPLE_RATE)
        end_sample = int(end_sec * SAMPLE_RATE)
        chunk = audio[start_sample:end_sample]

        words = _transcribe_chunk(asr, chunk)
        speaker = label_to_name.get(seg["speaker"], seg["speaker"])

        seg_text = []
        for w in words:
            text = w.get("text", "").strip()
            if not text:
                continue
            abs_start = float(w["start"]) + start_sec
            abs_end = float(w["end"]) + start_sec
            if abs_end < seg["start"] or abs_start > seg["end"]:
                continue
            seg_text.append(text)

        if not seg_text:
            continue

        # Group consecutive same-speaker segments into utterances
        if speaker == current_speaker:
            current_text.extend(seg_text)
            current_end = seg["end"]
        else:
            if current_speaker is not None and current_text:
                transcript.append({
                    "speaker": current_speaker,
                    "start": current_start,
                    "end": current_end,
                    "text": " ".join(current_text),
                })
            current_speaker = speaker
            current_text = seg_text
            current_start = seg["start"]
            current_end = seg["end"]

    if current_speaker is not None and current_text:
        transcript.append({
            "speaker": current_speaker,
            "start": current_start,
            "end": current_end,
            "text": " ".join(current_text),
        })

    report(f"ASR ✓ ({len(transcript)} utterances)")
    return transcript, diar_segments


def _assign_speaker(word_start, word_end, diar_segs):
    """Return speaker with most overlap with [word_start, word_end]."""
    best, best_ov = "Unknown", 0.0
    for seg in diar_segs:
        ov = min(word_end, seg["end"]) - max(word_start, seg["start"])
        if ov > best_ov:
            best_ov = ov
            best = seg["speaker"]
    return best


def _fullaudio_transcribe(audio_path, report):
    """Full-audio: ASR + diarization independently, assign speaker by overlap."""
    # 1. ASR
    asr = _get_asr()
    asr_words = asr.transcribe(str(audio_path))
    report(f"ASR ✓ ({len(asr_words)} words)")

    # 2. Diarization
    diarizer = _get_diarizer()
    diar_segments = diarizer.diarize(str(audio_path))
    report(f"Diarization ✓ ({len(diar_segments)} segments)")

    # 3. Name Mapping
    mapped = diarizer.name_map(str(audio_path), diar_segments)
    report(f"Name Mapping ✓ ({len(mapped)} segments)")

    # 4. Assign speaker to each word, group into utterances
    transcript = []
    current_speaker = None
    current_text = []
    current_start = None
    current_end = None

    for w in asr_words:
        text = w.get("text", "").strip()
        if not text:
            continue
        w_start = float(w.get("start", 0))
        w_end = float(w.get("end", w_start + 0.1))
        speaker = _assign_speaker(w_start, w_end, mapped)

        if speaker == current_speaker:
            current_text.append(text)
            current_end = w_end
        else:
            if current_speaker is not None and current_text:
                transcript.append({
                    "speaker": current_speaker,
                    "start": current_start,
                    "end": current_end,
                    "text": " ".join(current_text),
                })
            current_speaker = speaker
            current_text = [text]
            current_start = w_start
            current_end = w_end

    if current_speaker is not None and current_text:
        transcript.append({
            "speaker": current_speaker,
            "start": current_start,
            "end": current_end,
            "text": " ".join(current_text),
        })

    report(f"Merge ✓ ({len(transcript)} utterances)")
    return transcript, diar_segments


def process_meeting(audio_path, meeting_id=None, mode="pre_recorded",
                    progress_callback=None, pipeline="segment", num_speakers=None):
    """
    Process a meeting audio file.

    pipeline: "segment" (default, better accuracy) or "fullaudio" (legacy)
    num_speakers: if known (e.g. from admission), pass to diarizer for better accuracy
    """
    if meeting_id is None:
        meeting_id = str(uuid.uuid4())[:8]

    meeting_id = create_meeting(
        session_name=f"Meeting-{meeting_id}",
        mode=mode,
        audio_path=str(audio_path),
    )

    def report(stage):
        logger.info("Meeting %s: %s", meeting_id, stage)
        if progress_callback:
            progress_callback(stage)

    if pipeline == "segment":
        transcript, diar_segments = _segment_transcribe(audio_path, report, num_speakers=num_speakers)
    else:
        transcript, diar_segments = _fullaudio_transcribe(audio_path, report)

    # Store
    for utt in transcript:
        insert_transcript_utterance(
            meeting_id=meeting_id,
            speaker=utt["speaker"],
            start_time=utt["start"],
            end_time=utt.get("end", utt["start"] + 1),
            text=utt["text"],
        )

    update_meeting_status(meeting_id, "completed")
    logger.info("Meeting %s: completed (%d utterances)", meeting_id, len(transcript))

    return {
        "meeting_id": meeting_id,
        "transcript": transcript,
        "status": "completed",
    }
