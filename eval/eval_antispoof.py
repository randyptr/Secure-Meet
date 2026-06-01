"""
Anti-Spoofing Evaluation Script
Tests deepfake voice detection on real vs clone samples.

Metrics:
    - Per-sample scores table
    - EER (Equal Error Rate)
    - FAR / FRR at chosen threshold
    - t-DCF (Tandem Detection Cost Function)
    - Threshold sweep with t-DCF

Usage:
    python eval/eval_antispoof.py

Expects:
    antispoofing_eval_samples/
    ├── clone/    # AI-generated voice clones
    └── real/     # Genuine voice recordings
"""
import os
import sys
import json
import warnings
import numpy as np
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning, message="PySoundFile failed")
warnings.filterwarnings("ignore", category=FutureWarning, message="librosa.core.audio.__audioread_load")

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ── Config ────────────────────────────────────────────────────────────
THRESHOLD = 63            # bonafide% below this = spoof
SAMPLES_DIR = Path(__file__).parent.parent / "antispoofing_eval_samples"
CLONE_DIR = SAMPLES_DIR / "clone"
REAL_DIR = SAMPLES_DIR / "real"
RESULT_DIR = Path(__file__).parent / "result"
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}

# ── t-DCF Parameters (ASVspoof 2019 standard) ────────────────────────
TDCF_PARAMS = {
    "Pspoof": 0.05,         # Prior probability of spoof
    "Ptar": 0.9405,         # Prior probability of target speaker
    "Pnon": 0.0095,         # Prior probability of non-target speaker
    "Cmiss": 1,             # Cost of missing a target
    "Cfa": 10,              # Cost of false acceptance
    "Cfa_spoof": 10,        # Cost of accepting a spoof
}


def collect_files(directory):
    """Collect all audio files from a directory."""
    files = []
    for f in sorted(directory.iterdir()):
        if f.suffix.lower() in AUDIO_EXTS and not f.name.startswith("."):
            files.append(f)
    return files


def compute_eer(bonafide_scores, spoof_scores):
    """Compute Equal Error Rate (EER) from bonafide and spoof scores.

    Scores are bonafide% (higher = more likely real).
    """
    all_scores = np.concatenate([bonafide_scores, spoof_scores])
    labels = np.concatenate([np.ones(len(bonafide_scores)), np.zeros(len(spoof_scores))])

    # Sort thresholds
    thresholds = np.sort(np.unique(all_scores))
    # Add boundary thresholds
    thresholds = np.concatenate([[thresholds[0] - 1], thresholds, [thresholds[-1] + 1]])

    far_list = []
    frr_list = []

    for t in thresholds:
        # Predict: score >= threshold → bonafide, else spoof
        # FAR = spoof accepted as bonafide (spoof scores >= threshold)
        far = np.mean(spoof_scores >= t)
        # FRR = bonafide rejected as spoof (bonafide scores < threshold)
        frr = np.mean(bonafide_scores < t)
        far_list.append(far)
        frr_list.append(frr)

    far_arr = np.array(far_list)
    frr_arr = np.array(frr_list)

    # Find EER: where FAR ≈ FRR (interpolate crossing point)
    diff = far_arr - frr_arr
    # Find where diff changes sign
    idx = np.where(np.diff(np.sign(diff)))[0]
    if len(idx) == 0:
        eer = min(far_arr.min(), frr_arr.min())
    else:
        i = idx[0]
        # Linear interpolation
        if diff[i + 1] - diff[i] != 0:
            alpha = diff[i] / (diff[i] - diff[i + 1])
            eer = far_arr[i] + alpha * (far_arr[i + 1] - far_arr[i])
        else:
            eer = far_arr[i]

    return eer, thresholds, far_arr, frr_arr


def compute_tdcf(far, frr, params):
    """Compute Tandem Detection Cost Function (t-DCF).

    Simplified t-DCF for standalone CM (countermeasure) evaluation.
    Assumes ASV is perfect (P_miss_asv = 0, P_fa_asv = 0).

    t-DCF = C_miss^cm * π_tar * P_miss^cm + C_fa^cm * π_spoof * P_fa^cm
    """
    Ptar = params["Ptar"]
    Pspoof = params["Pspoof"]
    Cmiss = params["Cmiss"]
    Cfa_spoof = params["Cfa_spoof"]

    # CM miss = bonafide rejected (FRR), CM false accept = spoof accepted (FAR)
    tdcf = Cmiss * Ptar * frr + Cfa_spoof * Pspoof * far

    # Normalized by the default (always accept) cost
    default_cost = Cfa_spoof * Pspoof
    min_tdcf = np.min(tdcf)
    norm_min_tdcf = min_tdcf / default_cost if default_cost > 0 else min_tdcf

    return min_tdcf, norm_min_tdcf, tdcf



def run_eval():
    import librosa
    from transformers import pipeline

    # ── Validate directories ──────────────────────────────────────────
    if not CLONE_DIR.exists():
        print(f"Error: Clone directory not found: {CLONE_DIR}")
        sys.exit(1)
    if not REAL_DIR.exists():
        print(f"Error: Real directory not found: {REAL_DIR}")
        sys.exit(1)

    clone_files = collect_files(CLONE_DIR)
    real_files = collect_files(REAL_DIR)

    if not clone_files and not real_files:
        print("Error: No audio files found.")
        sys.exit(1)

    print(f"Found {len(clone_files)} clone samples, {len(real_files)} real samples\n")

    # ── Load model ────────────────────────────────────────────────────
    print("Loading DF_Arena_1B model...")
    pipe = pipeline(
        "antispoofing",
        model="Speech-Arena-2025/DF_Arena_1B_V_1",
        trust_remote_code=True,
        device="mps",
    )
    print("Model loaded.\n")

    # ── Run inference ─────────────────────────────────────────────────
    results = []
    bonafide_scores = []  # real% scores for real samples
    spoof_scores = []     # real% scores for clone samples

    header = f"{'File':<45} {'Type':<7} {'Label':<10} {'Spoof%':>8} {'Real%':>8}  {'Correct?'}"
    sep = "-" * 95
    print(header)
    print(sep)

    # Clone samples
    for f in clone_files:
        audio, sr = librosa.load(str(f), sr=16000)
        r = pipe(audio)
        spoof_pct = r["all_scores"]["spoof"] * 100
        real_pct = r["all_scores"]["bonafide"] * 100
        verdict = "bonafide" if real_pct >= THRESHOLD else "spoof"
        correct = verdict == "spoof"
        spoof_scores.append(real_pct)
        results.append({
            "file": f.name,
            "type": "clone",
            "label": verdict,
            "spoof_pct": round(spoof_pct, 2),
            "real_pct": round(real_pct, 2),
            "correct": correct,
        })
        mark = "  OK" if correct else "  MISS"
        print(f"{f.name:<45} {'CLONE':<7} {verdict:<10} {spoof_pct:>7.1f}% {real_pct:>7.1f}% {mark}")

    print()

    # Real samples
    for f in real_files:
        audio, sr = librosa.load(str(f), sr=16000)
        r = pipe(audio)
        spoof_pct = r["all_scores"]["spoof"] * 100
        real_pct = r["all_scores"]["bonafide"] * 100
        verdict = "bonafide" if real_pct >= THRESHOLD else "spoof"
        correct = verdict == "bonafide"
        bonafide_scores.append(real_pct)
        results.append({
            "file": f.name,
            "type": "real",
            "label": verdict,
            "spoof_pct": round(spoof_pct, 2),
            "real_pct": round(real_pct, 2),
            "correct": correct,
        })
        mark = "  OK" if correct else "  FALSE POS"
        print(f"{f.name:<45} {'REAL':<7} {verdict:<10} {spoof_pct:>7.1f}% {real_pct:>7.1f}% {mark}")

    # ── Summary at chosen threshold ───────────────────────────────────
    clone_results = [r for r in results if r["type"] == "clone"]
    real_results = [r for r in results if r["type"] == "real"]
    clones_caught = sum(1 for r in clone_results if r["correct"])
    reals_passed = sum(1 for r in real_results if r["correct"])

    # FAR & FRR at chosen threshold
    far_at_thresh = sum(1 for s in spoof_scores if s >= THRESHOLD) / len(spoof_scores) if spoof_scores else 0
    frr_at_thresh = sum(1 for s in bonafide_scores if s < THRESHOLD) / len(bonafide_scores) if bonafide_scores else 0

    print(f"\n{'=' * 95}")
    print(f"SUMMARY (threshold {THRESHOLD}%)")
    print(f"  Clones detected:  {clones_caught}/{len(clone_results)}")
    print(f"  Real passed:      {reals_passed}/{len(real_results)}")
    print(f"  Overall accuracy: {(clones_caught + reals_passed)}/{len(results)} ({(clones_caught + reals_passed)/len(results)*100:.1f}%)")
    print(f"  FAR  (spoof accepted as real):   {far_at_thresh*100:.1f}%")
    print(f"  FRR  (real rejected as spoof):   {frr_at_thresh*100:.1f}%")

    # ── EER ───────────────────────────────────────────────────────────
    bonafide_arr = np.array(bonafide_scores)
    spoof_arr = np.array(spoof_scores)

    print(f"\n{'=' * 95}")
    print("EER (Equal Error Rate)")
    eer, thresholds, far_arr, frr_arr = compute_eer(bonafide_arr, spoof_arr)
    print(f"  EER = {eer*100:.2f}%")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # ── t-DCF ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 95}")
    print("t-DCF (Tandem Detection Cost Function)")
    print(f"  Parameters: Pspoof={TDCF_PARAMS['Pspoof']}, Ptar={TDCF_PARAMS['Ptar']}, "
          f"Cmiss={TDCF_PARAMS['Cmiss']}, Cfa_spoof={TDCF_PARAMS['Cfa_spoof']}")

    min_tdcf, norm_min_tdcf, tdcf_curve = compute_tdcf(far_arr, frr_arr, TDCF_PARAMS)
    print(f"  min t-DCF       = {min_tdcf:.4f}")
    print(f"  norm min t-DCF  = {norm_min_tdcf:.4f}")

    # ── Threshold sweep ───────────────────────────────────────────────
    print(f"\n{'=' * 95}")
    print("THRESHOLD SWEEP (spoof if bonafide% < threshold)")
    print(f"  {'Threshold':<12} {'Clones blocked':<18} {'Real passed':<18} {'FAR':>8} {'FRR':>8} {'t-DCF':>8}  {'Accuracy'}")
    print(f"  {'-'*95}")
    for thresh in [40, 45, 50, 55, 60, 63, 65, 67, 70, 73, 75, 80]:
        cb = sum(1 for r in clone_results if r["real_pct"] < thresh)
        rp = sum(1 for r in real_results if r["real_pct"] >= thresh)
        total = cb + rp
        acc = total / len(results) * 100
        t_far = sum(1 for s in spoof_scores if s >= thresh) / len(spoof_scores) if spoof_scores else 0
        t_frr = sum(1 for s in bonafide_scores if s < thresh) / len(bonafide_scores) if bonafide_scores else 0
        t_tdcf = TDCF_PARAMS["Cmiss"] * TDCF_PARAMS["Ptar"] * t_frr + TDCF_PARAMS["Cfa_spoof"] * TDCF_PARAMS["Pspoof"] * t_far
        print(f"  {thresh}%{'':<9} {cb}/{len(clone_results):<16} {rp}/{len(real_results):<16} {t_far*100:>6.1f}% {t_frr*100:>6.1f}% {t_tdcf:>7.4f}  {total}/{len(results)} ({acc:.1f}%)")

    # ── Save results ──────────────────────────────────────────────────
    output = {
        "timestamp": datetime.now().isoformat(),
        "model": "Speech-Arena-2025/DF_Arena_1B_V_1",
        "threshold": THRESHOLD,
        "clone_samples": len(clone_results),
        "real_samples": len(real_results),
        "clones_detected": clones_caught,
        "reals_passed": reals_passed,
        "accuracy": round((clones_caught + reals_passed) / len(results) * 100, 2),
        "FAR_at_threshold": round(far_at_thresh * 100, 2),
        "FRR_at_threshold": round(frr_at_thresh * 100, 2),
        "EER": round(eer * 100, 4),
        "min_tDCF": round(min_tdcf, 4),
        "norm_min_tDCF": round(norm_min_tdcf, 4),
        "tDCF_params": TDCF_PARAMS,
        "results": results,
    }
    out_path = RESULT_DIR / "antispoof_eval.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    run_eval()
