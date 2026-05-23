"""
Run SecureMeet pipeline on AMI corpus test set (headset-mix).

Simulates online meeting audio by mixing individual headset recordings.
Uses segment-based pipeline (diarize → merge → transcribe per segment).

Usage (from SecureMeet root):
    python eval/run_eval_ami.py
    python eval/run_eval_ami.py --meetings ES2004a IS1009a --out eval/results_ami
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import SAMPLE_RATE
from src.pipeline import _get_asr, _get_diarizer
from src.utils.audio_io import save_audio
from src.utils.logging_setup import get_logger

logger = get_logger("eval_ami")

# Segment-based pipeline params (same as NOTSOFAR eval)
MERGE_GAP = 0.5
MIN_SEG_DURATION = 0.3
PAD_SECONDS = 0.1


def load_ami_test():
    """Load AMI test set from HuggingFace, return grouped by meeting."""
    from datasets import load_dataset
    ds = load_dataset("edinburghcstr/ami", "ihm", split="test")

    meetings = defaultdict(list)
    for row in ds:
        meetings[row["meeting_id"]].append(row)

    # Sort segments by begin_time within each meeting
    for mid in meetings:
        meetings[mid].sort(key=lambda x: x["begin_time"])

    return dict(meetings)


def create_headset_mix(segments, sr=SAMPLE_RATE):
    """Mix individual headset audio segments into one combined WAV."""
    # Find total duration
    max_end = max(seg["end_time"] for seg in segments)
    total_samples = int(max_end * sr) + sr  # +1s padding

    mixed = np.zeros(total_samples, dtype=np.float32)

    for seg in segments:
        audio = np.array(seg["audio"]["array"], dtype=np.float32)
        orig_sr = seg["audio"]["sampling_rate"]

        # Resample if needed
        if orig_sr != sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)

        start_sample = int(seg["begin_time"] * sr)
        end_sample = start_sample + len(audio)

        # Ensure we don't exceed buffer
        if end_sample > len(mixed):
            end_sample = len(mixed)
            audio = audio[:end_sample - start_sample]

        mixed[start_sample:end_sample] += audio

    # Normalize to prevent clipping
    peak = np.max(np.abs(mixed))
    if peak > 0:
        mixed = mixed / peak * 0.9

    return mixed


def build_reference(segments, meeting_id):
    """Build word-level SegLST reference from AMI segments."""
    seglst = []
    for seg in segments:
        text = seg["text"].strip().lower()
        if not text:
            continue
        # AMI segments are utterance-level, split into words
        words = text.split()
        duration = seg["end_time"] - seg["begin_time"]
        if len(words) == 0:
            continue

        # Distribute word timestamps evenly across the segment
        word_dur = duration / len(words)
        for i, word in enumerate(words):
            w_start = seg["begin_time"] + i * word_dur
            w_end = w_start + word_dur
            seglst.append({
                "session_id": meeting_id,
                "speaker": seg["speaker_id"],
                "start_time": round(float(w_start), 3),
                "end_time": round(float(w_end), 3),
                "words": word,
            })
    return seglst


def merge_same_speaker(diar_segs, gap=MERGE_GAP):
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


def transcribe_chunk(asr, audio_chunk):
    """Transcribe a numpy audio chunk via temp file."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as f:
        save_audio(f.name, audio_chunk, sr=SAMPLE_RATE)
        words = asr.transcribe(f.name)
    return words


def run_session(audio_mix, meeting_id, num_speakers=None):
    """Segment-based pipeline: diarize → merge → transcribe per segment."""
    audio_duration = len(audio_mix) / SAMPLE_RATE

    # Save mix to temp file for diarization
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        mix_path = f.name
        save_audio(mix_path, audio_mix, sr=SAMPLE_RATE)

    # 1. Diarization
    diar_segs = _get_diarizer().diarize(mix_path, num_speakers=num_speakers)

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

        start_sec = max(0, seg["start"] - PAD_SECONDS)
        end_sec = min(audio_duration, seg["end"] + PAD_SECONDS)
        start_sample = int(start_sec * SAMPLE_RATE)
        end_sample = int(end_sec * SAMPLE_RATE)
        chunk = audio_mix[start_sample:end_sample]

        time_offset = start_sec
        words = transcribe_chunk(asr, chunk)

        for w in words:
            text = w.get("text", "").strip()
            if not text:
                continue
            abs_start = float(w["start"]) + time_offset
            abs_end = float(w["end"]) + time_offset
            if abs_end < seg["start"] or abs_start > seg["end"]:
                continue
            seglst.append({
                "session_id": meeting_id,
                "speaker": seg["speaker"],
                "start_time": round(abs_start, 3),
                "end_time": round(abs_end, 3),
                "words": text,
            })

    # Cleanup
    import os
    os.unlink(mix_path)

    return seglst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="eval/results_ami")
    parser.add_argument("--meetings", nargs="*", default=None,
                        help="Only run these meeting IDs (e.g. ES2004a IS1009a)")
    parser.add_argument("--max-meetings", type=int, default=None,
                        help="Max number of meetings to process")
    parser.add_argument("--num-speakers", type=int, default=None,
                        help="Hint diarizer with known speaker count (AMI=4)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading AMI test set from HuggingFace...")
    all_meetings = load_ami_test()
    meeting_ids = sorted(all_meetings.keys())

    if args.meetings:
        meeting_ids = [m for m in meeting_ids if m in args.meetings]
    if args.max_meetings:
        meeting_ids = meeting_ids[:args.max_meetings]

    print(f"Evaluating {len(meeting_ids)} meeting(s)\n")
    all_hyp, all_ref, errors = [], [], []

    for i, mid in enumerate(meeting_ids, 1):
        segments = all_meetings[mid]
        n_speakers = len(set(s["speaker_id"] for s in segments))
        max_end = max(s["end_time"] for s in segments)
        print(f"[{i}/{len(meeting_ids)}] {mid}  ({n_speakers} speakers, {max_end/60:.1f} min)")

        # Build reference
        ref = build_reference(segments, mid)
        all_ref.extend(ref)

        t0 = time.time()
        try:
            # Create headset mix
            print("   Mixing headset audio...")
            audio_mix = create_headset_mix(segments)

            # Run pipeline (use known speaker count if provided, else from data)
            ns = args.num_speakers if args.num_speakers else n_speakers
            hyp = run_session(audio_mix, mid, num_speakers=ns)
            all_hyp.extend(hyp)
            print(f"   OK  {len(hyp)} hyp words | {len(ref)} ref words | {time.time()-t0:.1f}s\n")
        except Exception as e:
            logger.error("Meeting %s failed: %s", mid, e, exc_info=True)
            errors.append({"meeting": mid, "error": str(e)})
            print(f"   FAIL: {e}\n")

    hyp_path = out_dir / "hypothesis.seglst.json"
    ref_path = out_dir / "reference.seglst.json"
    hyp_path.write_text(json.dumps(all_hyp, indent=2))
    ref_path.write_text(json.dumps(all_ref, indent=2))

    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2))
        print(f"Warning: {len(errors)} meeting(s) failed")

    print(f"Hypothesis: {hyp_path}  ({len(all_hyp)} words)")
    print(f"Reference:  {ref_path}  ({len(all_ref)} words)")
    print(f"\nNext: python eval/score.py --results {args.out}")


if __name__ == "__main__":
    main()
