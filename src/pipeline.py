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


def process_meeting(audio_path, meeting_id=None, mode="pre_recorded", progress_callback=None):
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

    # 1. VAD
    vad = _get_vad()
    vad_segments = vad.detect(str(audio_path))
    report(f"VAD ✓ ({len(vad_segments)} segments)")

    # 2. ASR
    asr = _get_asr()
    asr_words = asr.transcribe(str(audio_path))
    report(f"ASR ✓ ({len(asr_words)} words)")

    # 3. Diarization
    diarizer = _get_diarizer()
    diar_segments = diarizer.diarize(str(audio_path))
    report(f"Diarization ✓ ({len(diar_segments)} segments)")

    # 4. Speaker Change Detection (from diar output)
    scd = SpeakerChangeDetector()
    changes = scd.detect(diar_segments)
    report(f"Speaker Change ✓ ({len(changes)} boundaries)")

    # 5. Name Mapping
    mapped = diarizer.name_map(str(audio_path), diar_segments)
    report(f"Name Mapping ✓ ({len(mapped)} segments)")

    # 6. Merge
    transcript = merge_transcript(asr_words, mapped)
    report(f"Merge ✓ ({len(transcript)} utterances)")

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
