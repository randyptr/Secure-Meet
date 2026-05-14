import json
from pathlib import Path

import numpy as np
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

from src.config import DATA_DIR
from src.models.anti_spoof import AntiSpoofDetector
from src.models.speaker_verify import SpeakerVerifier
from src.models.vad import VAD
from src.models.asr import ASR
from src.models.diarization import Diarizer
from src.utils.audio_io import load_audio, save_audio
from src.db.database import get_transcript_for_meeting
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

EVAL_OUTPUT = DATA_DIR / "outputs" / "eval_results.json"


def compute_eer(scores_pos, scores_neg):
    thresholds = np.sort(np.concatenate([scores_pos, scores_neg]))
    far = []
    frr = []
    for t in thresholds:
        far.append(np.mean(scores_neg >= t))
        frr.append(np.mean(scores_pos < t))
    far = np.array(far)
    frr = np.array(frr)
    diffs = np.abs(far - frr)
    eer_idx = np.argmin(diffs)
    eer = (far[eer_idx] + frr[eer_idx]) / 2.0
    return float(eer)


def compute_der(reference_rttm, hypothesis_rttm):
    metric = DiarizationErrorRate()
    with open(reference_rttm) as f:
        ref = Annotation().from_rttm(f.read())
    with open(hypothesis_rttm) as f:
        hyp = Annotation().from_rttm(f.read())
    return float(metric(ref, hyp))


def evaluate_anti_spoofing(test_files_bona, test_files_spoof):
    detector = AntiSpoofDetector()
    bona_scores = []
    spoof_scores = []
    for f in test_files_bona:
        audio = load_audio(f)
        _, score = detector.predict(audio)
        bona_scores.append(score)
        logger.info("Anti-spoof bona: %s → %.4f", Path(f).name, score)
    for f in test_files_spoof:
        audio = load_audio(f)
        _, score = detector.predict(audio)
        spoof_scores.append(score)
        logger.info("Anti-spoof spoof: %s → %.4f", Path(f).name, score)
    eer = compute_eer(np.array(bona_scores), np.array(spoof_scores))
    return {"eer": eer, "num_bona": len(bona_scores), "num_spoof": len(spoof_scores)}


def evaluate_speaker_verification(enrollment_dir, test_speakers=None):
    verifier = SpeakerVerifier()
    enroll_files = sorted(Path(enrollment_dir).glob("*.wav"))
    results = {"num_speakers": len(enroll_files), "same_speaker_sims": [], "cross_speaker_sims": []}

    # Enroll all speakers with first half of their audio
    for f in enroll_files:
        audio = load_audio(f)
        half = len(audio) // 2
        if half < 16000:
            continue
        name = f.stem.replace("enrollment_", "").replace("_", " ").title()
        verifier.enroll(name, "Speaker", [audio[:half]])

    # Verify same speaker with second half
    for f in enroll_files:
        audio = load_audio(f)
        half = len(audio) // 2
        if half < 16000:
            continue
        name = f.stem.replace("enrollment_", "").replace("_", " ").title()
        _, sim, passed = verifier.verify(audio[half:])
        results["same_speaker_sims"].append(sim)
        logger.info("Verification same: %s → %.4f (%s)", name, sim, "PASS" if passed else "FAIL")

    # Cross-speaker: compare stored embeddings directly
    from src.db.database import get_all_speaker_profiles
    profiles = get_all_speaker_profiles()
    for i in range(len(profiles)):
        for j in range(len(profiles)):
            if i == j:
                continue
            emb_i = np.frombuffer(profiles[i]["embedding"], dtype=np.float32)
            emb_j = np.frombuffer(profiles[j]["embedding"], dtype=np.float32)
            emb_i = emb_i / (np.linalg.norm(emb_i) + 1e-8)
            emb_j = emb_j / (np.linalg.norm(emb_j) + 1e-8)
            sim = float(np.dot(emb_i, emb_j))
            results["cross_speaker_sims"].append(sim)

    same = np.array(results["same_speaker_sims"])
    cross = np.array(results["cross_speaker_sims"])
    eer = compute_eer(same, cross)
    results["eer"] = eer
    results["same_mean"] = float(same.mean())
    results["cross_mean"] = float(cross.mean())
    return results


def evaluate_wer(reference_text, hypothesis_text):
    try:
        import jiwer
        return float(jiwer.wer(reference_text, hypothesis_text))
    except ImportError:
        ref_words = reference_text.lower().split()
        hyp_words = hypothesis_text.lower().split()
        d = np.zeros((len(ref_words) + 1, len(hyp_words) + 1))
        for i in range(len(ref_words) + 1):
            d[i, 0] = i
        for j in range(len(hyp_words) + 1):
            d[0, j] = j
        for i in range(1, len(ref_words) + 1):
            for j in range(1, len(hyp_words) + 1):
                if ref_words[i - 1] == hyp_words[j - 1]:
                    d[i, j] = d[i - 1, j - 1]
                else:
                    d[i, j] = min(d[i - 1, j], d[i, j - 1], d[i - 1, j - 1]) + 1
        return d[len(ref_words), len(hyp_words)] / max(1, len(ref_words))


def evaluate_ami_diarization(output_dir, max_meetings=5, max_duration=120):
    try:
        from datasets import load_dataset
        ds = load_dataset("diarizers-community/ami", "ihm", split="test")
    except Exception as e:
        logger.error("Failed to load AMI dataset: %s", e)
        return {"error": str(e)}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metric = DiarizationErrorRate()
    der_values = []

    for idx, sample in enumerate(ds):
        if idx >= max_meetings:
            break
        audio = sample["audio"]["array"]
        sr = sample["audio"]["sampling_rate"]
        max_samples = int(max_duration * sr)
        if len(audio) > max_samples:
            audio = audio[:max_samples]
        tmp_path = output_dir / f"ami_test_{idx}.wav"
        save_audio(tmp_path, audio, sr)

        diarizer = Diarizer()
        segments = diarizer.diarize(str(tmp_path))
        hyp = Annotation()
        for s in segments:
            hyp[Segment(s["start"], s["end"])] = s["speaker"]

        ref = Annotation()
        for start, end, speaker in zip(
            sample["timestamps_start"], sample["timestamps_end"], sample["speakers"]
        ):
            s, e = float(start), float(end)
            if e > max_duration:
                e = min(e, max_duration)
            if s >= max_duration:
                continue
            if s < e:
                ref[Segment(s, e)] = str(speaker)

        der = float(metric(ref, hyp))
        der_values.append(der)
        logger.info("AMI meeting %d: DER=%.4f", idx, der)

    return {"der_per_meeting": der_values, "der_mean": float(np.mean(der_values))}


def run_full_evaluation(enrollment_dir="Enrolment"):
    results = {}

    logger.info("=== Anti-Spoofing Evaluation ===")
    enrollment_files = [str(f) for f in Path(enrollment_dir).glob("*.wav")]
    if enrollment_files:
        results["anti_spoofing"] = evaluate_anti_spoofing(
            enrollment_files[:5],
            enrollment_files[5:10] if len(enrollment_files) >= 10 else enrollment_files[:2],
        )

    logger.info("=== Speaker Verification Evaluation ===")
    if enrollment_files:
        results["speaker_verification"] = evaluate_speaker_verification(enrollment_dir)

    logger.info("=== AMI Diarization Evaluation ===")
    results["ami_diarization"] = evaluate_ami_diarization(
        DATA_DIR / "outputs" / "ami_eval", max_meetings=5
    )

    EVAL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_OUTPUT, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Evaluation complete: %s", EVAL_OUTPUT)

    for metric, value in results.items():
        print(f"  {metric}: {value}")

    return results


if __name__ == "__main__":
    run_full_evaluation()
