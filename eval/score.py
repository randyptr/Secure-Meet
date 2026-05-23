"""
Score SecureMeet hypothesis against NOTSOFAR ground truth using meeteval.

Usage:
    pip install meeteval simplejson
    python eval/score.py
    python eval/score.py --results eval/results --collar 5
"""
import argparse
import json
import sys
from pathlib import Path


def check_meeteval():
    try:
        import meeteval
        return meeteval
    except ImportError:
        sys.exit("meeteval not installed. Run: pip install meeteval")


def aggregate(per_session_dict):
    """Aggregate per-session ErrorRate objects into overall error_rate."""
    total_errors = sum(r.errors for r in per_session_dict.values())
    total_length = sum(r.length for r in per_session_dict.values())
    return total_errors / total_length if total_length > 0 else float("nan")


def print_results(name, per_session):
    print(f"\n{'─'*55}")
    print(f"  {name}")
    print(f"{'─'*55}")

    overall = aggregate(per_session)
    print(f"  Overall : {overall:.2%}")

    print(f"\n  {'Session':<20} {'WER':>8}  {'Errors':>7} / {'Total':>7}")
    print(f"  {'─'*48}")
    for sid in sorted(per_session.keys()):
        r = per_session[sid]
        print(f"  {sid:<20} {r.error_rate:>7.2%}  {r.errors:>7} / {r.length:>7}")

    return overall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="eval/results")
    parser.add_argument("--collar",  type=float, default=5.0)
    args = parser.parse_args()

    meeteval = check_meeteval()

    results_dir = Path(args.results)
    hyp_path = results_dir / "hypothesis.seglst.json"
    ref_path = results_dir / "reference.seglst.json"

    if not hyp_path.exists():
        sys.exit(f"{hyp_path} not found. Run run_eval.py first.")
    if not ref_path.exists():
        sys.exit(f"{ref_path} not found.")

    ref = meeteval.io.load(str(ref_path), parse_float=float)
    hyp = meeteval.io.load(str(hyp_path), parse_float=float)

    sessions = list(ref.groupby("session_id").keys())
    print(f"\nScoring {len(sessions)} session(s)  (collar={args.collar}s)")
    print(f"   Hypothesis : {hyp_path}  ({len(hyp)} segments)")
    print(f"   Reference  : {ref_path}  ({len(ref)} segments)")

    summary = {}

    # 1. cpWER (speaker-attributed, no time constraint)
    try:
        cpwer = meeteval.wer.cpwer(reference=ref, hypothesis=hyp)
        overall = print_results("cpWER  (speaker-attributed, no time constraint)", cpwer)
        summary["cpWER"] = round(overall, 4)
    except Exception as e:
        print(f"\n  cpWER failed: {e}")

    # 2. tcpWER (primary NOTSOFAR metric)
    try:
        tcpwer = meeteval.wer.tcpwer(reference=ref, hypothesis=hyp, collar=args.collar)
        overall = print_results("tcpWER  (primary — time-constrained, speaker-attributed)", tcpwer)
        summary["tcpWER"] = round(overall, 4)
        print(f"\n  NOTSOFAR SC baseline : 46.8%")
        diff = overall - 0.468
        arrow = "worse" if diff > 0 else "better"
        print(f"  Your result          : {overall:.2%}  ({arrow} by {abs(diff):.2%})")
    except Exception as e:
        print(f"\n  tcpWER failed: {e}")

    # 3. tcORC-WER (speaker-agnostic)
    try:
        tcorcwer = meeteval.wer.tcorcwer(reference=ref, hypothesis=hyp, collar=args.collar)
        overall = print_results("tcORC-WER  (speaker-agnostic, time-constrained)", tcorcwer)
        summary["tcORC-WER"] = round(overall, 4)
    except Exception as e:
        print(f"\n  tcORC-WER failed: {e}")

    print(f"\n{'='*55}\n")

    summary_path = results_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
