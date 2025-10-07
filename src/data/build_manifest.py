from __future__ import annotations

import argparse
import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.utils.io_utils import ensure_dir


RNG_SEED = 42


def find_images(root: Path, exts: Iterable[str] = (".jpg", ".jpeg", ".png")) -> List[Path]:
    exts_norm = {e.lower() for e in exts}
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts_norm]


def md5_bytes(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_labels_sd198(img_paths: List[Path], root: Path) -> Dict[Path, str]:
    labels = {}
    container_dirs = {"images", "image", "imgs", "data", "dataset"}
    for p in img_paths:
        rel = p.relative_to(root)
        parts = list(rel.parts)
        # Find first directory part that is not a generic container
        chosen = "unknown"
        for part in parts[:-1]:  # exclude filename
            if part.lower() not in container_dirs:
                chosen = part
                break
        labels[p] = chosen
    return labels


def load_ham10000_labels(root: Path) -> Optional[Dict[str, str]]:
    # Map image_id -> diagnosis label from HAM10000_metadata.csv
    meta = root / "HAM10000_metadata.csv"
    if not meta.exists():
        # Try a generic metadata.csv fallback
        for candidate in root.glob("*.csv"):
            if candidate.name.lower().startswith("ham10000"):
                meta = candidate
                break
        else:
            return None
    df = pd.read_csv(meta)
    # Common columns: image_id, dx
    image_col = "image_id" if "image_id" in df.columns else None
    label_col = "dx" if "dx" in df.columns else None
    if image_col is None or label_col is None:
        return None
    return dict(zip(df[image_col].astype(str), df[label_col].astype(str)))


def infer_labels_ham10000(img_paths: List[Path], root: Path) -> Dict[Path, str]:
    id_to_label = load_ham10000_labels(root) or {}
    labels = {}
    for p in img_paths:
        stem = p.stem  # image_id
        labels[p] = id_to_label.get(stem, "unknown")
    return labels


def sample_paths(paths: List[Path], limit: int) -> List[Path]:
    if limit <= 0 or limit >= len(paths):
        return paths
    rnd = random.Random(RNG_SEED)
    return rnd.sample(paths, limit)


def safe_image_info(path: Path) -> Tuple[Optional[int], Optional[int], Optional[float], Optional[str]]:
    try:
        with Image.open(path) as im:
            im.verify()  # quick header check
        with Image.open(path) as im2:
            width, height = im2.size
        size_kb = round(path.stat().st_size / 1024.0, 2)
        return width, height, size_kb, None
    except Exception as e:  # noqa: BLE001
        return None, None, None, str(e)


def build_manifest(dataset: str, raw_root: Path, sample: int, out_dir: Path) -> Dict:
    ensure_dir(out_dir)
    img_paths = find_images(raw_root)
    selected = sample_paths(img_paths, sample)

    if dataset == "HAM10000":
        labels_map = infer_labels_ham10000(selected, raw_root)
    else:
        labels_map = infer_labels_sd198(selected, raw_root)

    rows: List[Dict[str, object]] = []
    errors: List[Tuple[Path, str]] = []
    hash_to_paths: Dict[str, List[Path]] = defaultdict(list)
    class_counts: Counter[str] = Counter()

    for p in selected:
        width, height, size_kb, err = safe_image_info(p)
        label = labels_map.get(p, "unknown")
        if err is None:
            file_md5 = md5_bytes(p)
            hash_to_paths[file_md5].append(p)
            class_counts[label] += 1
        else:
            errors.append((p, err))

        rows.append({
            "filename": str(p.relative_to(raw_root)),
            "label": label,
            "width": width if width is not None else "",
            "height": height if height is not None else "",
            "size_kb": size_kb if size_kb is not None else "",
        })

    # Write CSV
    csv_path = out_dir / f"{dataset}_data_manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label", "width", "height", "size_kb"])
        writer.writeheader()
        writer.writerows(rows)

    # Duplicates report
    dup_groups = [paths for paths in hash_to_paths.values() if len(paths) > 1]
    dups_txt = out_dir / f"{dataset}_duplicates.txt"
    if dup_groups:
        with dups_txt.open("w", encoding="utf-8") as f:
            for group in dup_groups:
                f.write("\n".join(str(p) for p in group) + "\n\n")
    else:
        with dups_txt.open("w", encoding="utf-8") as f:
            f.write("No duplicates found among sampled files.\n")

    # Errors report
    errs_txt = out_dir / f"{dataset}_corrupted.txt"
    if errors:
        with errs_txt.open("w", encoding="utf-8") as f:
            for p, err in errors:
                f.write(f"{p}: {err}\n")
    else:
        with errs_txt.open("w", encoding="utf-8") as f:
            f.write("No corrupted files among sampled files.\n")

    # Plot top-10 classes
    fig_dir = out_dir / "figures"
    ensure_dir(fig_dir)
    if class_counts:
        top10 = class_counts.most_common(10)
        labels, counts = zip(*top10)
        plt.figure(figsize=(10, 4))
        bars = plt.bar(range(len(labels)), counts, color="#4c72b0")
        plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
        plt.ylabel("Count (sampled)")
        plt.title(f"{dataset} - Top 10 classes (sampled)")
        for bar, c in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(c), ha="center", va="bottom", fontsize=8)
        fig_path = fig_dir / f"{dataset}_class_hist.png"
        plt.tight_layout()
        plt.savefig(fig_path, dpi=150)
        plt.close()
    else:
        fig_path = None

    return {
        "csv": str(csv_path),
        "duplicates": str(dups_txt),
        "corrupted": str(errs_txt),
        "histogram": str(fig_path) if fig_path else "",
        "num_sampled": len(selected),
        "num_errors": len(errors),
        "num_dupe_groups": len(dup_groups),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build sampled data manifest and checks")
    parser.add_argument("--dataset", choices=["HAM10000", "SD-198"], required=True)
    parser.add_argument("--sample", type=int, default=400, help="Number of images to sample")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    raw_root = project_root / "data" / "raw" / args.dataset
    out_dir = project_root / "reports"

    result = build_manifest(args.dataset, raw_root, args.sample, out_dir)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


