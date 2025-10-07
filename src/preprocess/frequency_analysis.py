from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.utils.io_utils import ensure_dir


RNG_SEED = 42


def find_images(root: Path, exts: tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> List[Path]:
    exts_norm = {e.lower() for e in exts}
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts_norm]


def load_and_prep_image(path: Path, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not load {path}")
    bgr_resized = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32) / 255.0


def create_lowpass_filter(shape: Tuple[int, int], cutoff: float = 0.3) -> np.ndarray:
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    mask = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)
    mask = mask / np.max(mask)
    return np.where(mask <= cutoff, 1.0, 0.0)


def create_highpass_filter(shape: Tuple[int, int], cutoff: float = 0.1) -> np.ndarray:
    return 1.0 - create_lowpass_filter(shape, cutoff)


def apply_frequency_filter(image: np.ndarray, filter_mask: np.ndarray) -> np.ndarray:
    f_transform = np.fft.fft2(image)
    f_shift = np.fft.fftshift(f_transform)
    f_filtered = f_shift * filter_mask
    f_ishift = np.fft.ifftshift(f_filtered)
    img_filtered = np.fft.ifft2(f_ishift)
    return np.real(img_filtered)


def create_comparison_grid(
    images: List[np.ndarray],
    titles: List[str],
    out_path: Path,
    figsize: Tuple[int, int] = (15, 8),
) -> None:
    n_images = len(images)
    cols = 5
    rows = (n_images + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(rows * cols):
        row, col = i // cols, i % cols
        ax = axes[row, col]
        
        if i < n_images:
            img = images[i]
            if len(img.shape) == 2:  # grayscale
                ax.imshow(img, cmap='gray')
            else:  # spectrum
                ax.imshow(np.log(np.abs(img) + 1), cmap='hot')
            ax.set_title(titles[i], fontsize=10)
        else:
            ax.axis('off')
        
        ax.axis('off')
    
    plt.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def analyze_frequency_domain(image_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Load and prepare image
    img = load_and_prep_image(image_path)
    
    # Compute FFT and magnitude spectrum
    f_transform = np.fft.fft2(img)
    f_shift = np.fft.fftshift(f_transform)
    magnitude_spectrum = np.abs(f_shift)
    
    # Create filters
    lowpass_filter = create_lowpass_filter(img.shape, cutoff=0.3)
    highpass_filter = create_highpass_filter(img.shape, cutoff=0.1)
    
    # Apply filters
    img_lowpass = apply_frequency_filter(img, lowpass_filter)
    img_highpass = apply_frequency_filter(img, highpass_filter)
    
    # Normalize outputs
    img_lowpass = np.clip(img_lowpass, 0, 1)
    img_highpass = np.clip(img_highpass, 0, 1)
    
    return img, magnitude_spectrum, img_lowpass, img_highpass, f_shift


def run_frequency_analysis(dataset: str, project_root: Path, num_samples: int = 5) -> None:
    raw_root = project_root / "data" / "raw" / dataset
    out_dir = project_root / "reports" / "figures" / "frequency_domain"
    ensure_dir(out_dir)
    
    all_imgs = find_images(raw_root)
    rng = random.Random(RNG_SEED)
    selected = rng.sample(all_imgs, min(num_samples, len(all_imgs)))
    
    all_images = []
    all_titles = []
    
    for i, img_path in enumerate(selected):
        try:
            img, spectrum, lowpass, highpass, f_shift = analyze_frequency_domain(img_path)
            
            # Store results for this image
            all_images.extend([img, spectrum, lowpass, highpass])
            all_titles.extend([
                f"Original {i+1}",
                f"Spectrum {i+1}",
                f"Low-pass {i+1}",
                f"High-pass {i+1}"
            ])
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    # Create comparison grid
    grid_path = out_dir / f"{dataset}_frequency_analysis.png"
    create_comparison_grid(all_images, all_titles, grid_path)
    print(f"Saved frequency analysis to: {grid_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Frequency domain analysis")
    parser.add_argument("--dataset", choices=["HAM10000", "SD-198"], required=True)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    run_frequency_analysis(args.dataset, project_root, args.samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
