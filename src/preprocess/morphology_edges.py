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
    return gray


def apply_morphological_operations(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply dilation, erosion, opening, closing operations."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    
    # Dilation
    dilated = cv2.dilate(image, kernel, iterations=1)
    
    # Erosion
    eroded = cv2.erode(image, kernel, iterations=1)
    
    # Opening (erosion followed by dilation)
    opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    
    # Closing (dilation followed by erosion)
    closed = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    
    return dilated, eroded, opened, closed


def apply_edge_detection(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Canny and Sobel edge detection."""
    # Canny edge detection
    canny = cv2.Canny(image, 50, 150)
    
    # Sobel edge detection
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel = np.uint8(np.clip(sobel, 0, 255))
    
    return canny, sobel


def overlay_edges_on_original(original: np.ndarray, edges: np.ndarray, color: Tuple[int, int, int] = (255, 0, 0)) -> np.ndarray:
    """Overlay edge map on original image."""
    # Convert grayscale to 3-channel
    original_3ch = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    
    # Create colored edge map
    edge_3ch = np.zeros_like(original_3ch)
    edge_3ch[edges > 0] = color
    
    # Blend images
    overlay = cv2.addWeighted(original_3ch, 0.7, edge_3ch, 0.3, 0)
    return overlay


def create_morphology_grid(
    images: List[np.ndarray],
    titles: List[str],
    out_path: Path,
    figsize: Tuple[int, int] = (20, 12),
) -> None:
    """Create comparison grid for morphological operations."""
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
            if len(img.shape) == 3:  # BGR overlay
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:  # grayscale
                ax.imshow(img, cmap='gray')
            ax.set_title(titles[i], fontsize=10)
        else:
            ax.axis('off')
        
        ax.axis('off')
    
    plt.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def analyze_morphology_and_edges(image_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Complete morphological and edge analysis pipeline."""
    # Load and prepare image
    img = load_and_prep_image(image_path)
    
    # Apply morphological operations
    dilated, eroded, opened, closed = apply_morphological_operations(img)
    
    # Apply edge detection
    canny, sobel = apply_edge_detection(img)
    
    # Create overlays
    canny_overlay = overlay_edges_on_original(img, canny, (255, 0, 0))  # Red
    sobel_overlay = overlay_edges_on_original(img, sobel, (0, 255, 0))  # Green
    
    return img, dilated, eroded, opened, closed, canny, sobel, canny_overlay, sobel_overlay


def run_morphology_analysis(dataset: str, project_root: Path, num_samples: int = 10) -> None:
    """Run morphological operations and edge detection analysis."""
    processed_root = project_root / "data" / "processed" / dataset
    out_dir = project_root / "reports" / "figures" / "morphology_edges"
    ensure_dir(out_dir)
    
    all_imgs = find_images(processed_root)
    rng = random.Random(RNG_SEED)
    selected = rng.sample(all_imgs, min(num_samples, len(all_imgs)))
    
    all_images = []
    all_titles = []
    
    for i, img_path in enumerate(selected):
        try:
            img, dilated, eroded, opened, closed, canny, sobel, canny_overlay, sobel_overlay = analyze_morphology_and_edges(img_path)
            
            # Store results for this image
            all_images.extend([img, dilated, eroded, opened, closed, canny, sobel, canny_overlay, sobel_overlay])
            all_titles.extend([
                f"Original {i+1}",
                f"Dilated {i+1}",
                f"Eroded {i+1}",
                f"Opened {i+1}",
                f"Closed {i+1}",
                f"Canny {i+1}",
                f"Sobel {i+1}",
                f"Canny Overlay {i+1}",
                f"Sobel Overlay {i+1}"
            ])
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    # Create comparison grid
    grid_path = out_dir / f"{dataset}_morphology_edges.png"
    create_morphology_grid(all_images, all_titles, grid_path)
    print(f"Saved morphology analysis to: {grid_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Morphological operations and edge detection")
    parser.add_argument("--dataset", choices=["HAM10000", "SD-198"], required=True)
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    run_morphology_analysis(args.dataset, project_root, args.samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
