"""SecureMeet — FastAPI Backend"""
import sys, os, uuid, json, tempfile, io
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, UploadFile, File, Form, Query
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import numpy as np

# ── Pre-load ALL models at startup ──────────────────────────────────
print("Pre-loading models...")
from src.pipeline import _get_detector, _get_verifier, _get_vad, _get_asr, _get_diarizer
from src.pipeline import admit_attendee, get_session_id, process_meeting
from src.config import DATA_DIR
from src.db.database import init_db, get_all_speaker_profiles, delete_speaker_profile, get_transcript_for_meeting, get_meeting, get_all_meetings
from src.utils.audio_io import load_audio, save_audio
from src.utils.reset import clear_session

print("  Garystafford Anti-Spoofing..."); _get_detector()
print("  ECAPA-TDNN..."); _get_verifier()
print("  VAD..."); _get_vad()
print("  Whisper..."); _get_asr()
print("  Diarization..."); _get_diarizer()
print("All models loaded.")

init_db()

app = FastAPI(title="SecureMeet")

# ── Helpers ─────────────────────────────────────────────────────────

def save_upload(file: UploadFile, prefix="audio") -> Path:
    ext = Path(file.filename).suffix or ".wav"
    dest = DATA_DIR / "uploads" / f"{prefix}_{uuid.uuid4().hex[:8]}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(file.file.read())
    return dest


# ── API Routes ──────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok", "models_loaded": True}


@app.post("/api/enroll")
def api_enroll(name: str = Form(...), role: str = Form(""), audio: UploadFile = File(...)):
    dest = DATA_DIR / "enrollments" / f"{name}_{uuid.uuid4().hex[:6]}.wav"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(audio.file.read())
    return {"status": "saved", "file": str(dest.name)}


@app.post("/api/enroll/commit")
def api_enroll_commit(name: str = Form(...), role: str = Form("")):
    files = sorted(DATA_DIR.glob(f"enrollments/{name}_*.wav"))
    if not files:
        return JSONResponse({"error": f"No utterances for '{name}'"}, 400)
    utts = [load_audio(f) for f in files]
    verifier = _get_verifier()
    # Delete existing profile if re-enrolling
    existing = get_all_speaker_profiles()
    for p in existing:
        if p["name"] == name:
            delete_speaker_profile(p["id"])
            break
    pid = verifier.enroll(name, role or "", utts)
    return {"profile_id": pid, "name": name, "utterances": len(utts)}


@app.get("/api/profiles")
def api_profiles():
    profiles = get_all_speaker_profiles()
    return [{"id": p["id"], "name": p["name"], "role": p["role"] or "", "created": p["created_at"]} for p in profiles]


@app.delete("/api/profiles/{profile_id}")
def api_delete_profile(profile_id: int):
    delete_speaker_profile(profile_id)
    return {"status": "deleted"}


@app.post("/api/admit")
def api_admit(audio: UploadFile = File(...)):
    tmp = save_upload(audio, "admit")
    sid = get_session_id()
    try:
        result = admit_attendee(str(tmp), sid)
        return {"session_id": sid, **result}
    finally:
        tmp.unlink(missing_ok=True)


@app.post("/api/meeting/process")
async def api_process_meeting(audio: UploadFile = File(...), mode: str = Form("pre_recorded")):
    import queue, threading

    tmp = save_upload(audio, "meeting")
    progress_q = queue.Queue()

    def progress_cb(stage):
        progress_q.put(stage)

    result_holder = [None]
    error_holder = [None]

    def run_pipeline():
        try:
            result_holder[0] = process_meeting(str(tmp), mode=mode, progress_callback=progress_cb)
        except Exception as e:
            error_holder[0] = str(e)
        finally:
            progress_q.put(None)  # sentinel
            tmp.unlink(missing_ok=True)

    thread = threading.Thread(target=run_pipeline)
    thread.start()

    def event_stream():
        while True:
            try:
                stage = progress_q.get(timeout=15)
            except queue.Empty:
                # Send heartbeat to keep connection alive
                yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"
                continue
            if stage is None:
                # Pipeline finished
                if error_holder[0]:
                    yield f"data: {json.dumps({'type': 'error', 'message': error_holder[0]})}\n\n"
                else:
                    out = result_holder[0]
                    yield f"data: {json.dumps({'type': 'done', 'meeting_id': out['meeting_id'], 'utterances': len(out['transcript']), 'transcript': out['transcript']})}\n\n"
                break
            else:
                yield f"data: {json.dumps({'type': 'progress', 'stage': stage})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/meeting/process-path")
async def api_process_meeting_path(body: dict):
    import queue, threading

    audio_path = Path(body.get("path", ""))
    mode = body.get("mode", "pre_recorded")

    if not audio_path.exists():
        return JSONResponse({"error": f"File not found: {audio_path}"}, 400)

    progress_q = queue.Queue()

    def progress_cb(stage):
        progress_q.put(stage)

    result_holder = [None]
    error_holder = [None]

    def run_pipeline():
        try:
            result_holder[0] = process_meeting(str(audio_path), mode=mode, progress_callback=progress_cb)
        except Exception as e:
            error_holder[0] = str(e)
        finally:
            progress_q.put(None)

    thread = threading.Thread(target=run_pipeline)
    thread.start()

    def event_stream():
        while True:
            try:
                stage = progress_q.get(timeout=15)
            except queue.Empty:
                yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"
                continue
            if stage is None:
                if error_holder[0]:
                    yield f"data: {json.dumps({'type': 'error', 'message': error_holder[0]})}\n\n"
                else:
                    out = result_holder[0]
                    yield f"data: {json.dumps({'type': 'done', 'meeting_id': out['meeting_id'], 'utterances': len(out['transcript']), 'transcript': out['transcript']})}\n\n"
                break
            else:
                yield f"data: {json.dumps({'type': 'progress', 'stage': stage})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/meetings")
def api_list_meetings():
    meetings = get_all_meetings()
    return [{"id": m["id"], "session_name": m["session_name"], "status": m["status"],
             "started_at": m["started_at"], "completed_at": m["completed_at"]} for m in meetings]


@app.get("/api/meeting/{meeting_id}/transcript")
def api_transcript(meeting_id: str):
    utterances = get_transcript_for_meeting(meeting_id)
    return {"meeting_id": meeting_id, "transcript": utterances}


@app.post("/api/intelligence/summary")
def api_summary(meeting_id: str = Form(...)):
    from src.intelligence.summarizer import generate_summary
    try:
        result = generate_summary(meeting_id)
        return {"summary": result}
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)


@app.post("/api/intelligence/report")
def api_report(meeting_id: str = Form(...), attendee: str = Form(...)):
    from src.intelligence.summarizer import generate_personal_report
    try:
        result = generate_personal_report(meeting_id, attendee)
        return {"report": result}
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)


@app.post("/api/intelligence/qa")
def api_qa(meeting_id: str = Form(...), question: str = Form(...)):
    from src.intelligence.rag_engine import RAGEngine
    try:
        engine = RAGEngine()
        result = engine.query(meeting_id, question)
        return result
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)


# ── Serve Frontend ──────────────────────────────────────────────────

HTML_PATH = Path(__file__).parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PATH.read_text()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, log_level="info")
