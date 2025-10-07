from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.utils.io_utils import ensure_dir


RNG_SEED = 42


def find_images(root: Path, exts: Iterable[str] = (".jpg", ".jpeg", ".png")) -> List[Path]:
    exts_norm = {e.lower() for e in exts}
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts_norm]


def preprocess_image_bgr(bgr: np.ndarray, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    # 1) Resize
    bgr_resized = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)

    # 2) BGR->LAB
    lab = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2LAB)

    # 2b) Normalize intensity on L channel to full range
    l, a, b = cv2.split(lab)
    l = cv2.normalize(l, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # 3) CLAHE on L channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)

    # Merge back
    lab_clahe = cv2.merge((l_clahe, a, b))

    # 4) Denoise (Gaussian blur)
    bgr_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    bgr_denoised = cv2.GaussianBlur(bgr_clahe, (3, 3), sigmaX=0.5)

    return bgr_denoised


def save_comparison_grid(pairs: List[Tuple[np.ndarray, np.ndarray]], out_path: Path, cols: int = 5) -> None:
    rows = (len(pairs) + cols - 1) // cols
    fig, axes = plt.subplots(rows * 2, cols, figsize=(3 * cols, 3 * rows * 2))
    axes = np.array(axes).reshape(rows * 2, cols)
    for idx, (orig, proc) in enumerate(pairs[: rows * cols]):
        r = idx // cols
        c = idx % cols
        ax1 = axes[2 * r, c]
        ax2 = axes[2 * r + 1, c]
        ax1.imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
        ax1.axis("off")
        ax1.set_title("Before")
        ax2.imshow(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
        ax2.axis("off")
        ax2.set_title("After")
    plt.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_pipeline(dataset: str, project_root: Path, sample: int = 100) -> List[Path]:
    raw_root = project_root / "data" / "raw" / dataset
    out_root = project_root / "data" / "processed" / dataset
    ensure_dir(out_root)

    all_imgs = find_images(raw_root)
    rng = random.Random(RNG_SEED)
    selected = rng.sample(all_imgs, min(sample, len(all_imgs)))

    saved_paths: List[Path] = []
    example_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for p in selected:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        processed = preprocess_image_bgr(bgr)
        out_path = out_root / (p.stem + "_proc.jpg")
        cv2.imwrite(str(out_path), processed, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        saved_paths.append(out_path)

        if len(example_pairs) < 10:
            example_pairs.append((bgr, processed))

    # Save comparison grid
    grid_path = project_root / "reports" / "figures" / "preprocessing_examples" / f"{dataset}_before_after.png"
    save_comparison_grid(example_pairs, grid_path)
    return saved_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess a sample from datasets")
    parser.add_argument("--dataset", choices=["HAM10000", "SD-198"], required=True)
    parser.add_argument("--sample", type=int, default=100)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    paths = run_pipeline(args.dataset, project_root, args.sample)
    for p in paths[:10]:
        print(p)
    print(f"Saved {len(paths)} processed images to data/processed/{args.dataset}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


