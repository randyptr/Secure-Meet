from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class SpeakerChangeDetector:
    def detect(self, diarization_segments):
        if not diarization_segments:
            return []
        changes = []
        prev_speaker = diarization_segments[0].get("speaker")
        for seg in diarization_segments[1:]:
            if seg.get("speaker") != prev_speaker:
                changes.append(seg["start"])
                prev_speaker = seg.get("speaker")
        return changes
