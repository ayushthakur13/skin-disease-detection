from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops

from src.utils.io_utils import ensure_dir


RNG_SEED = 42


def find_images(root: Path, exts: tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> List[Path]:
    exts_norm = {e.lower() for e in exts}
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts_norm]


def load_and_prep_image(path: Path, size: Tuple[int, int] = (224, 224)) -> Tuple[np.ndarray, np.ndarray]:
    """Load image and return both RGB and grayscale versions."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not load {path}")
    bgr_resized = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2GRAY)
    return rgb, gray


def extract_glcm_features(gray_image: np.ndarray) -> Dict[str, float]:
    """Extract GLCM texture features."""
    # Quantize to 8 levels for GLCM
    gray_quantized = (gray_image // 32).astype(np.uint8)
    
    # Compute GLCM
    glcm = graycomatrix(gray_quantized, distances=[1], angles=[0, 45, 90, 135], levels=8, symmetric=True, normed=True)
    
    # Extract features
    contrast = graycoprops(glcm, 'contrast').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    energy = graycoprops(glcm, 'energy').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    
    return {
        'glcm_contrast': contrast,
        'glcm_homogeneity': homogeneity,
        'glcm_energy': energy,
        'glcm_correlation': correlation
    }


def extract_color_histogram(rgb_image: np.ndarray, bins: int = 8) -> Dict[str, float]:
    """Extract color histogram features."""
    hist_features = {}
    
    for i, channel in enumerate(['R', 'G', 'B']):
        hist, _ = np.histogram(rgb_image[:, :, i], bins=bins, range=(0, 256))
        hist_normalized = hist / hist.sum()
        
        for j in range(bins):
            hist_features[f'hist_{channel}_{j}'] = hist_normalized[j]
    
    return hist_features


def extract_shape_features(gray_image: np.ndarray) -> Dict[str, float]:
    """Extract simple shape features using Otsu thresholding."""
    # Apply Otsu thresholding to create binary mask
    _, binary = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Find connected components
    labeled = label(binary)
    regions = regionprops(labeled)
    
    if len(regions) == 0:
        return {'area': 0.0, 'perimeter': 0.0, 'circularity': 0.0}
    
    # Use largest region
    largest_region = max(regions, key=lambda x: x.area)
    
    area = largest_region.area
    perimeter = largest_region.perimeter
    circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
    
    return {
        'area': area,
        'perimeter': perimeter,
        'circularity': circularity
    }


def infer_label_from_path(path: Path, dataset: str) -> str:
    """Infer class label from file path."""
    if dataset == "HAM10000":
        # For HAM10000, we need to look up the actual diagnosis from metadata
        # Since we're working with processed files, we'll use a simple approach
        # Extract the ISIC ID and try to map it to a label
        filename = path.stem.replace('_proc', '')  # Remove _proc suffix
        if filename.startswith('ISIC_'):
            # For now, return a generic label - in practice you'd look up the metadata
            return "melanoma"  # Placeholder - should be looked up from metadata
        return "unknown"
    else:  # SD-198
        # For SD-198, we need to find the original file to get the class label
        # The processed file name should correspond to the original file
        filename = path.stem.replace('_proc', '')  # Remove _proc suffix
        
        # Try to find the original file in the raw directory
        project_root = Path(__file__).resolve().parents[2]
        raw_root = project_root / "data" / "raw" / "SD-198" / "images"
        
        # Search for the original file in all subdirectories
        for ext in ['.jpg', '.jpeg', '.png']:
            search_pattern = f"{filename}{ext}"
            for class_dir in raw_root.iterdir():
                if class_dir.is_dir():
                    original_file = class_dir / search_pattern
                    if original_file.exists():
                        return class_dir.name
        
        return "unknown"


def extract_all_features(image_path: Path, dataset: str) -> Dict[str, any]:
    """Extract all classical features from an image."""
    try:
        rgb, gray = load_and_prep_image(image_path)
        
        # Extract features
        glcm_features = extract_glcm_features(gray)
        color_features = extract_color_histogram(rgb)
        shape_features = extract_shape_features(gray)
        
        # Combine all features
        features = {
            'filename': image_path.name,
            'dataset': dataset,
            'label': infer_label_from_path(image_path, dataset),
            **glcm_features,
            **color_features,
            **shape_features
        }
        
        return features
        
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def create_visualizations(df: pd.DataFrame, out_dir: Path) -> None:
    """Create feature visualization plots."""
    ensure_dir(out_dir)
    
    # Filter out unknown labels
    df_filtered = df[df['label'] != 'unknown'].copy()
    
    if len(df_filtered) == 0:
        print("No valid labels found for visualization")
        return
    
    # Get top classes for better visualization
    top_classes = df_filtered['label'].value_counts().head(10).index
    
    # 1. Boxplot of GLCM contrast per class
    plt.figure(figsize=(12, 6))
    df_top = df_filtered[df_filtered['label'].isin(top_classes)]
    sns.boxplot(data=df_top, x='label', y='glcm_contrast')
    plt.title('GLCM Contrast Distribution by Class')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(out_dir / 'glcm_contrast_boxplot.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Scatterplot of energy vs homogeneity
    plt.figure(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(top_classes)))
    
    for i, class_name in enumerate(top_classes):
        class_data = df_top[df_top['label'] == class_name]
        plt.scatter(class_data['glcm_energy'], class_data['glcm_homogeneity'], 
                   label=class_name, alpha=0.7, color=colors[i])
    
    plt.xlabel('GLCM Energy')
    plt.ylabel('GLCM Homogeneity')
    plt.title('Energy vs Homogeneity Scatter Plot')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(out_dir / 'energy_vs_homogeneity_scatter.png', dpi=150, bbox_inches='tight')
    plt.close()


def run_classical_feature_extraction(dataset: str, project_root: Path, num_samples: int = 200) -> None:
    """Run classical feature extraction pipeline."""
    processed_root = project_root / "data" / "processed" / dataset
    out_dir = project_root / "reports" / "figures" / "classical_features"
    features_file = project_root / "data" / "features_classical.csv"
    
    ensure_dir(out_dir)
    ensure_dir(features_file.parent)
    
    all_imgs = find_images(processed_root)
    rng = random.Random(RNG_SEED)
    selected = rng.sample(all_imgs, min(num_samples, len(all_imgs)))
    
    print(f"Processing {len(selected)} images from {dataset}...")
    
    all_features = []
    for img_path in selected:
        features = extract_all_features(img_path, dataset)
        if features is not None:
            all_features.append(features)
    
    if not all_features:
        print("No features extracted!")
        return
    
    # Convert to DataFrame
    df = pd.DataFrame(all_features)
    
    # Append to existing CSV or create new one
    if features_file.exists():
        existing_df = pd.read_csv(features_file)
        combined_df = pd.concat([existing_df, df], ignore_index=True)
        combined_df.to_csv(features_file, index=False)
        print(f"Appended {len(df)} feature vectors to {features_file} (total: {len(combined_df)})")
    else:
        df.to_csv(features_file, index=False)
        print(f"Saved {len(df)} feature vectors to {features_file}")
    
    # Create visualizations using all data
    if features_file.exists():
        all_df = pd.read_csv(features_file)
        create_visualizations(all_df, out_dir)
        print(f"Saved visualizations to {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Classical feature extraction")
    parser.add_argument("--dataset", choices=["HAM10000", "SD-198"], required=True)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    run_classical_feature_extraction(args.dataset, project_root, args.samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
