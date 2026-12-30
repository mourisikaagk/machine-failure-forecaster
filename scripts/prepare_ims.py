"""CLI script to extract features from the real NASA IMS Bearing Dataset.

Usage (Windows PowerShell):
    python scripts/prepare_ims.py --source "C:\\path\\to\\extracted_ims" --workers 4
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ims_loader import build_ims_dataset
from config import IMS_FEATURES_PATH, IMS_INFO_PATH


def main():
    parser = argparse.ArgumentParser(description="Extract time/FFT/envelope features from NASA IMS bearing data.")
    parser.add_argument("--source", required=True, help="Folder containing 1st_test, 2nd_test, 3rd_test/4th_test")
    parser.add_argument("--output", default=str(IMS_FEATURES_PATH), help="Output CSV path")
    parser.add_argument("--info", default=str(IMS_INFO_PATH), help="Output provenance JSON path")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    args = parser.parse_args()

    print(f"Building IMS feature dataset from: {args.source}")
    df, info = build_ims_dataset(
        args.source,
        output_csv=args.output,
        info_json=args.info,
        max_workers=args.workers,
        progress_cb=print,
    )
    print(f"Done! Saved {len(df)} rows across {df['machine_id'].nunique()} bearings to {args.output}")
    for eid, s in info["experiments"].items():
        print(f"  {eid}: {s['status']} | rows={s.get('rows_extracted', 0)} | failed={s.get('failed_bearings', [])}")


if __name__ == "__main__":
    main()
