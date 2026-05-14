from src.config import DATA_DIR
from src.db.database import get_transcript_for_meeting, get_meeting
from src.intelligence.llm_client import LLMClient
from src.intelligence.prompt_templates import (
    build_summary_prompt,
    build_personal_report_prompt,
)
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


def generate_summary(meeting_id):
    client = _get_client()
    utterances = get_transcript_for_meeting(meeting_id)
    if not utterances:
        return "*No transcript available for this meeting.*"

    meeting = get_meeting(meeting_id)
    speakers = list(set(u["speaker"] for u in utterances))
    transcript_text = "\n".join(
        f"[{u['speaker']} | {u['start_time']:.0f}s-{u['end_time']:.0f}s]: {u['text']}"
        for u in utterances
    )
    duration = max(u["end_time"] for u in utterances) if utterances else 0

    system, user = build_summary_prompt(transcript_text, speakers, duration)
    result = client.generate(system, user)

    output_path = DATA_DIR / "outputs" / "summaries" / f"{meeting_id}.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result)
    logger.info("Summary saved: %s", output_path)
    return result


def generate_personal_report(meeting_id, attendee_name):
    client = _get_client()
    utterances = get_transcript_for_meeting(meeting_id)
    if not utterances:
        return "*No transcript available for this meeting.*"

    transcript_text = "\n".join(
        f"[{u['speaker']} | {u['start_time']:.0f}s-{u['end_time']:.0f}s]: {u['text']}"
        for u in utterances
    )

    system, user = build_personal_report_prompt(transcript_text, attendee_name)
    result = client.generate(system, user)

    output_path = DATA_DIR / "outputs" / "personal_reports" / f"{meeting_id}_{attendee_name}.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result)
    logger.info("Personal report saved: %s", output_path)
    return result
