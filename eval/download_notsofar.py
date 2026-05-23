"""
Download NOTSOFAR dev-set-1 (single-channel) from HuggingFace.

Structure downloaded per meeting:
    MTG_<id>/
        sc_<device>/ch0.wav      ← single-channel far-field audio
        gt_transcription.json    ← ground truth (speaker, start, end, text)

Requires:
    huggingface-cli login   (or export HF_TOKEN=hf_...)

Usage:
    python eval/download_notsofar.py
    python eval/download_notsofar.py --dest eval/data --sessions 3
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi
from tqdm import tqdm

REPO_ID     = "microsoft/NOTSOFAR"
REPO_TYPE   = "dataset"
DEV_VERSION = "240825.1_dev1"
MTG_PREFIX  = f"benchmark-datasets/dev_set/{DEV_VERSION}/MTG"


def get_api() -> HfApi:
    api = HfApi()
    try:
        api.whoami()
    except Exception:
        sys.exit("❌  Not logged in. Run: huggingface-cli login  (or export HF_TOKEN=hf_...)")
    return api


def list_meetings(api: HfApi) -> list[str]:
    """Return meeting-level subfolder paths (e.g. .../MTG/MTG_30860)."""
    items = list(api.list_repo_tree(
        repo_id=REPO_ID, repo_type=REPO_TYPE,
        path_in_repo=MTG_PREFIX, recursive=False
    ))
    return sorted(item.path for item in items if not hasattr(item, "size"))


def sc_devices_in_meeting(api: HfApi, meeting_path: str) -> list[str]:
    """Return paths of single-channel device folders (sc_*) inside a meeting."""
    items = list(api.list_repo_tree(
        repo_id=REPO_ID, repo_type=REPO_TYPE,
        path_in_repo=meeting_path, recursive=False
    ))
    return [
        item.path for item in items
        if not hasattr(item, "size") and Path(item.path).name.startswith("sc_")
    ]


def download_file(api: HfApi, hf_path: str, local_dir: Path) -> Path:
    local_path = local_dir / hf_path
    if local_path.exists():
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    api.hf_hub_download(
        repo_id=REPO_ID, repo_type=REPO_TYPE,
        filename=hf_path, local_dir=str(local_dir)
    )
    return local_path


def download_meeting(api: HfApi, meeting_path: str, local_dir: Path) -> dict | None:
    """Download one SC device audio + GT for a meeting. Returns session info or None."""
    sc_devices = sc_devices_in_meeting(api, meeting_path)
    if not sc_devices:
        return None

    # pick first SC device (e.g. sc_plaza_0)
    sc_path = sc_devices[0]
    meeting_id = Path(meeting_path).name
    device = Path(sc_path).name

    # download ch0.wav
    audio_hf = f"{sc_path}/ch0.wav"
    gt_hf    = f"{meeting_path}/gt_transcription.json"

    audio_local = download_file(api, audio_hf, local_dir)
    gt_local    = download_file(api, gt_hf,    local_dir)

    return {"meeting_id": meeting_id, "device": device,
            "audio": str(audio_local), "gt": str(gt_local)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest",     default="eval/data",  help="Local download dir")
    parser.add_argument("--sessions", type=int, default=None, help="Max meetings to download")
    parser.add_argument("--workers",  type=int, default=4)
    args = parser.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    api = get_api()

    print("🔍 Listing NOTSOFAR meetings...")
    meetings = list_meetings(api)
    if args.sessions:
        meetings = meetings[:args.sessions]
    print(f"   {len(meetings)} meeting(s) to download\n")

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_meeting, api, m, dest): m for m in meetings}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Meetings"):
            meeting = futures[fut]
            mid = Path(meeting).name
            try:
                info = fut.result()
                if info:
                    results.append(info)
                    tqdm.write(f"  ✅ {mid}  ({info['device']})")
                else:
                    tqdm.write(f"  ⚠️  {mid}  no SC device found")
            except Exception as e:
                tqdm.write(f"  ❌ {mid}: {e}")

    print(f"\n✅ Downloaded {len(results)} session(s) → {dest.resolve()}")
    print("Next: python eval/run_eval.py")


if __name__ == "__main__":
    main()
