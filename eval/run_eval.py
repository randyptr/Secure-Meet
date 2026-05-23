"""
Run SecureMeet pipeline on NOTSOFAR sessions - word-level SegLST output.

VAD-guided pipeline:
  1. Diarization → speaker segments (who spoke when)
  2. Merge consecutive same-speaker segments (give Whisper more context)
  3. Per segment: cut audio → Whisper transcribe → tag words with speaker

Usage (from SecureMeet root):
    python eval/run_eval.py
    python eval/run_eval.py --data eval/data --out eval/results --sessions 3
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import SAMPLE_RATE
from src.pipeline import _get_asr, _get_diarizer
from src.utils.audio_io import load_audio, save_audio
from src.utils.logging_setup import get_logger

logger = get_logger("eval")

MTG_PREFIX = "benchmark-datasets/dev_set/240825.1_dev1/MTG"

# Merge same-speaker segments with gaps smaller than this
MERGE_GAP = 0.5  # seconds
# Minimum segment duration to bother transcribing
MIN_SEG_DURATION = 0.3  # seconds
# Padding around each segment to give Whisper context
PAD_SECONDS = 0.1
# Windowed mode: sliding window size and overlap
WINDOW_SIZE = 30.0   # seconds — Whisper works best with ~30s chunks
WINDOW_OVERLAP = 5.0 # seconds — overlap between windows to avoid edge artifacts


def find_sessions(data_dir):
    sessions = []
    mtg_root = data_dir / MTG_PREFIX
    if not mtg_root.exists():
        return sessions
    for gt_file in sorted(mtg_root.rglob("gt_transcription.json")):
        meeting_dir = gt_file.parent
        meeting_id = meeting_dir.name
        wavs = list(meeting_dir.glob("sc_*/ch0.wav"))
        if not wavs:
            continue
        sessions.append({
            "meeting_id": meeting_id,
            "device":     wavs[0].parent.name,
            "audio_path": wavs[0],
            "gt_path":    gt_file,
        })
    return sessions


def merge_same_speaker(diar_segs, gap=MERGE_GAP):
    """Merge consecutive segments from the same speaker if gap < threshold."""
    if not diar_segs:
        return []
    # Sort by start time
    segs = sorted(diar_segs, key=lambda s: s["start"])
    merged = [dict(segs[0])]
    for s in segs[1:]:
        prev = merged[-1]
        if s["speaker"] == prev["speaker"] and (s["start"] - prev["end"]) < gap:
            prev["end"] = max(prev["end"], s["end"])
        else:
            merged.append(dict(s))
    return merged


def transcribe_chunk(asr, audio_chunk):
    """Transcribe a numpy audio chunk, return word list with local timestamps."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
        save_audio(f.name, audio_chunk, sr=SAMPLE_RATE)
        words = asr.transcribe(f.name)
    return words


def assign_speaker(word_start, word_end, diar_segs):
    """Return speaker with most overlap with [word_start, word_end]."""
    best, best_ov = "Unknown", 0.0
    for seg in diar_segs:
        ov = min(word_end, seg["end"]) - max(word_start, seg["start"])
        if ov > best_ov:
            best_ov = ov
            best = seg["speaker"]
    return best


def run_session_fullaudio(audio_path, meeting_id):
    """Full-audio: ASR + diarization independently, merge by overlap."""
    asr_words = _get_asr().transcribe(str(audio_path))
    diar_segs = _get_diarizer().diarize(str(audio_path))

    seglst = []
    for w in asr_words:
        text = w.get("text", "").strip()
        if not text:
            continue
        seglst.append({
            "session_id": meeting_id,
            "speaker":    assign_speaker(w["start"], w["end"], diar_segs),
            "start_time": round(float(w["start"]), 3),
            "end_time":   round(float(w["end"]), 3),
            "words":      text,
        })
    return seglst


def run_session_segment(audio_path, meeting_id, num_speakers=None):
    """Segment-based: diarize → merge → transcribe per segment."""
    audio = load_audio(str(audio_path), sr=SAMPLE_RATE)
    audio_duration = len(audio) / SAMPLE_RATE

    # 1. Diarization → speaker segments (implicitly detects speech)
    diar_segs = _get_diarizer().diarize(str(audio_path), num_speakers=num_speakers)

    # 2. Merge consecutive same-speaker segments
    merged = merge_same_speaker(diar_segs)
    logger.info("Diarization: %d raw → %d merged segments", len(diar_segs), len(merged))

    # 3. Transcribe each segment
    asr = _get_asr()
    seglst = []

    for seg in merged:
        seg_dur = seg["end"] - seg["start"]
        if seg_dur < MIN_SEG_DURATION:
            continue

        # Cut audio with small padding
        start_sec = max(0, seg["start"] - PAD_SECONDS)
        end_sec = min(audio_duration, seg["end"] + PAD_SECONDS)
        start_sample = int(start_sec * SAMPLE_RATE)
        end_sample = int(end_sec * SAMPLE_RATE)
        chunk = audio[start_sample:end_sample]

        # Offset from padding (words are relative to chunk start)
        time_offset = start_sec

        words = transcribe_chunk(asr, chunk)

        for w in words:
            text = w.get("text", "").strip()
            if not text:
                continue
            abs_start = float(w["start"]) + time_offset
            abs_end = float(w["end"]) + time_offset
            # Only keep words that fall within the actual segment (not padding)
            if abs_end < seg["start"] or abs_start > seg["end"]:
                continue
            seglst.append({
                "session_id": meeting_id,
                "speaker":    seg["speaker"],
                "start_time": round(abs_start, 3),
                "end_time":   round(abs_end, 3),
                "words":      text,
            })

    return seglst


def run_session_windowed(audio_path, meeting_id):
    """Hybrid: sliding-window ASR (full context) + diarization speaker assignment."""
    audio = load_audio(str(audio_path), sr=SAMPLE_RATE)
    audio_duration = len(audio) / SAMPLE_RATE

    # 1. Diarization → speaker segments
    diar_segs = _get_diarizer().diarize(str(audio_path))
    logger.info("Diarization: %d segments", len(diar_segs))

    # 2. Transcribe in sliding windows
    asr = _get_asr()
    step = WINDOW_SIZE - WINDOW_OVERLAP
    all_words = []  # (abs_start, abs_end, text) — deduplicated later

    window_start = 0.0
    while window_start < audio_duration:
        window_end = min(window_start + WINDOW_SIZE, audio_duration)
        start_sample = int(window_start * SAMPLE_RATE)
        end_sample = int(window_end * SAMPLE_RATE)
        chunk = audio[start_sample:end_sample]

        words = transcribe_chunk(asr, chunk)

        for w in words:
            text = w.get("text", "").strip()
            if not text:
                continue
            abs_start = float(w["start"]) + window_start
            abs_end = float(w["end"]) + window_start

            # In overlap region, only keep words from the window whose center
            # is closer to the word (avoids duplicates)
            if window_start > 0:
                overlap_boundary = window_start + WINDOW_OVERLAP / 2
                if abs_start < overlap_boundary:
                    continue  # previous window already covered this

            all_words.append((abs_start, abs_end, text))

        window_start += step

    logger.info("ASR: %d words from %d windows", len(all_words),
                int((audio_duration - WINDOW_OVERLAP) / step) + 1)

    # 3. Assign speaker to each word using diarization
    seglst = []
    for abs_start, abs_end, text in all_words:
        seglst.append({
            "session_id": meeting_id,
            "speaker":    assign_speaker(abs_start, abs_end, diar_segs),
            "start_time": round(abs_start, 3),
            "end_time":   round(abs_end, 3),
            "words":      text,
        })

    return seglst


def run_session(audio_path, meeting_id, mode="segment", num_speakers=None):
    if mode == "fullaudio":
        return run_session_fullaudio(audio_path, meeting_id)
    if mode == "windowed":
        return run_session_windowed(audio_path, meeting_id)
    return run_session_segment(audio_path, meeting_id, num_speakers=num_speakers)


def gt_to_seglst(gt_path, meeting_id):
    """Convert NOTSOFAR gt_transcription.json to word-level SegLST."""
    entries = json.loads(gt_path.read_text())
    seglst = []
    for e in entries:
        # Use word-level timing if available
        for word, wstart, wend in e.get("word_timing", []):
            if word.strip():
                seglst.append({
                    "session_id": meeting_id,
                    "speaker":    e["speaker_id"],
                    "start_time": round(float(wstart), 3),
                    "end_time":   round(float(wend), 3),
                    "words":      word.strip(),
                })
        # Fallback to segment-level
        if not e.get("word_timing") and e.get("text", "").strip():
            seglst.append({
                "session_id": meeting_id,
                "speaker":    e["speaker_id"],
                "start_time": round(float(e["start_time"]), 3),
                "end_time":   round(float(e["end_time"]), 3),
                "words":      e["text"].strip(),
            })
    return seglst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",     default="eval/data")
    parser.add_argument("--out",      default="eval/results")
    parser.add_argument("--sessions", type=int, default=None)
    parser.add_argument("--meetings", nargs="*", default=None,
                        help="Only run these meeting IDs (e.g. MTG_30879 MTG_30917)")
    parser.add_argument("--mode", default="segment", choices=["segment", "fullaudio", "windowed"],
                        help="segment=per-segment ASR, fullaudio=full-audio, windowed=sliding-window ASR + diar speaker")
    args = parser.parse_args()

    data_dir = Path(args.data)
    out_dir  = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    sessions = find_sessions(data_dir)
    if not sessions:
        sys.exit(f"No sessions found in {data_dir}. Run download_notsofar.py first.")
    if args.meetings:
        sessions = [s for s in sessions if s["meeting_id"] in args.meetings]
    if args.sessions:
        sessions = sessions[:args.sessions]

    print(f"Evaluating {len(sessions)} session(s)  mode={args.mode}\n")
    all_hyp, all_ref, errors = [], [], []

    for i, sess in enumerate(sessions, 1):
        mid = sess["meeting_id"]
        print(f"[{i}/{len(sessions)}] {mid} / {sess['device']}")
        ref = gt_to_seglst(sess["gt_path"], mid)
        all_ref.extend(ref)
        t0 = time.time()
        try:
            hyp = run_session(sess["audio_path"], mid, mode=args.mode)
            all_hyp.extend(hyp)
            print(f"   OK  {len(hyp)} hyp words | {len(ref)} ref words | {time.time()-t0:.1f}s\n")
        except Exception as e:
            logger.error("Session %s failed: %s", mid, e, exc_info=True)
            errors.append({"session": mid, "error": str(e)})
            print(f"   FAIL: {e}\n")

    hyp_path = out_dir / "hypothesis.seglst.json"
    ref_path = out_dir / "reference.seglst.json"
    hyp_path.write_text(json.dumps(all_hyp, indent=2))
    ref_path.write_text(json.dumps(all_ref, indent=2))

    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2))
        print(f"Warning: {len(errors)} session(s) failed")

    print(f"Hypothesis: {hyp_path}  ({len(all_hyp)} words)")
    print(f"Reference:  {ref_path}  ({len(all_ref)} words)")
    print(f"\nNext: python eval/score.py")


if __name__ == "__main__":
    main()
