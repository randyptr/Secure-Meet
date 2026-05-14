def build_summary_prompt(transcript_text, attendees, duration):
    system = (
        "You are an expert meeting analyst. Produce a structured meeting summary "
        "based ONLY on the transcript provided. Use markdown formatting. "
        "Output the summary directly — do NOT add any introductory text, "
        "concluding remarks, or meta-commentary about the transcript itself. "
        "Start immediately with the summary content."
    )
    user = f"""Analyze this meeting transcript and output the following sections using markdown headers. Do not add any text before or after the report.

## Meeting Overview
- Date, duration ({duration:.0f}s), attendees: {', '.join(attendees)}
- Topics discussed

## Key Decisions
- Bulleted list of decisions made

## Open Issues
- Items raised but not resolved

## Topic Timeline
- Chronological breakdown of discussion topics

## Conversation Dynamics
- Speaking time distribution if discernible

Transcript:
{transcript_text}
"""
    return system, user


def build_personal_report_prompt(transcript_text, attendee_name):
    system = (
        f"You are a personal assistant to {attendee_name}. You create personalized "
        f"post-meeting briefs focused EXCLUSIVELY on {attendee_name}'s perspective. "
        f"Only include information directly relevant to them. "
        f"Use second person ('you', 'your'). Output the report directly using markdown "
        f"headers — do NOT add any introductory or concluding text outside the report."
    )
    user = f"""Generate a PERSONALIZED report for {attendee_name} from this meeting transcript. 
Use markdown headers. Do not add any text before or after the report.

## What You Said
- Summarize {attendee_name}'s contributions and proposals during the meeting

## Your Action Items
- List any tasks assigned to or volunteered by {attendee_name}, with deadlines if mentioned

## Decisions Affecting You
- Meeting outcomes that are relevant to {attendee_name}'s role or work

## What You Should Do Next
- Recommendations for {attendee_name}'s follow-up based on the meeting discussion

Transcript:
{transcript_text}
"""
    return system, user


def build_rag_qa_prompt(question, context_chunks):
    system = (
        "You answer questions about a meeting based ONLY on the provided transcript chunks. "
        "Cite sources by speaker and timestamp. If the answer is not in the chunks, say so."
    )
    chunks_formatted = "\n\n---\n\n".join(
        f"[{c['speaker']} | {c['start_time']:.0f}s-{c['end_time']:.0f}s]: {c['text']}"
        for c in context_chunks
    )
    user = f"Question: {question}\n\nRelevant transcript chunks:\n{chunks_formatted}"
    return system, user
