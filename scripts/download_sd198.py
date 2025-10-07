#!/usr/bin/env python3
"""
SD-198 acquisition helper (standard library only).

This script does NOT auto-download SD-198. It provides manual steps and can
unpack local archives into data/raw/SD-198.

Project page / dataset link (updated):
  https://huggingface.co/datasets/resyhgerwshshgdfghsdfgh/SD-198

Usage examples:
  python scripts/download_sd198.py --print-instructions
  python scripts/download_sd198.py --unpack "E:/Downloads/SD-198.zip"
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "SD-198"


def print_manual_instructions() -> None:
    print(
        (
            "Manual download required for SD-198:\n"
            "1) Visit: https://huggingface.co/datasets/resyhgerwshshgdfghsdfgh/SD-198\n"
            "2) Follow the dataset page instructions to obtain the archive(s).\n"
            "3) After downloading, place the archive locally.\n"
            "4) Run:\n"
            "   python scripts/download_sd198.py --unpack <path-to-zip>\n"
            "5) Alternatively, extract manually into data/raw/SD-198.\n"
        )
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def unpack_zip_to_raw(zip_path: Path) -> None:
    ensure_dir(RAW_DIR)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)
    print(f"Extracted to: {RAW_DIR}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SD-198 acquisition helper")
    parser.add_argument(
        "--print-instructions",
        action="store_true",
        help="Print manual download steps and exit",
    )
    parser.add_argument(
        "--unpack",
        type=str,
        default=None,
        help="Path to a locally downloaded SD-198 zip to unpack into data/raw/SD-198",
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


