from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

from src.utils.io_utils import ensure_dir, list_files, sha256_of_file, write_json


def validate_dataset(root: Path, name: str) -> Dict:
    result = {"dataset": name, "root": str(root), "exists": root.exists()}
    if not root.exists():
        result["num_files"] = 0
        result["ext_counts"] = {}
        return result

    files = list_files(root)
    result["num_files"] = len(files)
    ext_counts: Dict[str, int] = {}
    for p in files:
        ext_counts[p.suffix.lower()] = ext_counts.get(p.suffix.lower(), 0) + 1
    result["ext_counts"] = dict(sorted(ext_counts.items()))
    return result


def maybe_hash_metadata_csv(root: Path) -> Dict[str, str]:
    meta = {}
    for cand in ["HAM10000_metadata.csv", "metadata.csv", "labels.csv"]:
        p = root / cand
        if p.exists():
            meta[cand] = sha256_of_file(p)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate raw dataset folders")
    parser.add_argument(
        "--dataset",
        choices=["HAM10000", "SD-198"],
        required=True,
        help="Which dataset to validate",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional path to write JSON report (under reports/ if not set)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    raw_root = project_root / "data" / "raw" / args.dataset

    summary = validate_dataset(raw_root, args.dataset)
    summary["metadata_hashes"] = maybe_hash_metadata_csv(raw_root)

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = project_root / "reports" / f"{args.dataset}_raw_validation.json"
    ensure_dir(out_path.parent)
    write_json(out_path, summary)
    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


