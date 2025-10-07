#!/usr/bin/env python3
"""
HAM10000 acquisition helper (standard library only).

This script does NOT download from Kaggle automatically. It prints the exact
manual steps required and can unpack locally downloaded archives into
data/raw/HAM10000.

Expected inputs after manual download:
- HAM10000 images (two image folders or a zip) and metadata CSV

Usage examples:
  python scripts/download_ham10000.py --print-instructions
  python scripts/download_ham10000.py --unpack "E:/Downloads/HAM10000.zip"

All extracted data are placed under data/raw/HAM10000.
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "HAM10000"


def print_manual_instructions() -> None:
    print(
        (
            "Manual download required for HAM10000 (Kaggle):\n"
            "1) Create/login to Kaggle account.\n"
            "2) Visit: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000\n"
            "3) Accept terms, then download the dataset zip(s).\n"
            "4) Option A: Place the downloaded zip in a known location and run:\n"
            "   python scripts/download_ham10000.py --unpack <path-to-zip>\n"
            "5) Option B: If you already have extracted folders (e.g., HAM10000_images, metadata),\n"
            "   copy them under data/raw/HAM10000 yourself.\n"
        )
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def unpack_zip_to_raw(zip_path: Path) -> None:
    ensure_dir(RAW_DIR)
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Extract preserving structure under RAW_DIR
        zf.extractall(RAW_DIR)
    print(f"Extracted to: {RAW_DIR}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HAM10000 acquisition helper")
    parser.add_argument(
        "--print-instructions",
        action="store_true",
        help="Print manual Kaggle steps and exit",
    )
    parser.add_argument(
        "--unpack",
        type=str,
        default=None,
        help="Path to a locally downloaded HAM10000 zip to unpack into data/raw/HAM10000",
    )

    args = parser.parse_args(argv)

    if args.print_instructions or not args.unpack:
        print_manual_instructions()

    if args.unpack:
        zip_path = Path(args.unpack)
        if not zip_path.exists():
            print(f"ERROR: zip not found: {zip_path}", file=sys.stderr)
            return 2
        if not zipfile.is_zipfile(zip_path):
            print(f"ERROR: not a zip file: {zip_path}", file=sys.stderr)
            return 3
        unpack_zip_to_raw(zip_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


