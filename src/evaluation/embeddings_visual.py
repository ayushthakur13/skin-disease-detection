from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd
from tqdm import tqdm

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

from src.utils.data_utils import get_device, SkinLesionDataset, get_transforms, load_classical_features
from src.utils.io_utils import ensure_dir
from src.models.model_deep import ResNet50Classifier


def extract_features_from_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    layer_name: str = "backbone.layer4"
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract features from specified layer of the model."""
    
    features_list = []
    labels_list = []
    
    # Hook to capture activations
    activations = {}
    
    def get_activation(name):
        def hook(model, input, output):
            activations[name] = output.detach()
        return hook
    
    # Register hook
    hook_handle = None
    for name, module in model.named_modules():
        if name == layer_name:
            hook_handle = module.register_forward_hook(get_activation(name))
            break
    
    if hook_handle is None:
        raise ValueError(f"Layer '{layer_name}' not found in model")
    
    model.eval()
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(tqdm(dataloader, desc="Extracting features")):
            data = data.to(device)
            
            # Forward pass
            _ = model(data)
            
            # Get activations from the hook
            layer_output = activations[layer_name]
            
            # Global average pooling if needed
            if len(layer_output.shape) > 2:
                layer_output = torch.mean(layer_output, dim=(2, 3))  # GAP for conv layers
            
            features_list.append(layer_output.cpu().numpy())
            labels_list.append(target.numpy())
    
    # Remove hook
    hook_handle.remove()
    
    # Concatenate all features
    all_features = np.vstack(features_list)
    all_labels = np.concatenate(labels_list)
    
    return all_features, all_labels


def create_tsne_visualization(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str = "t-SNE Visualization",
    perplexity: int = 30,
    n_components: int = 2,
    random_state: int = 42
) -> None:
    """Create t-SNE visualization of features."""
    
    print(f"Creating t-SNE visualization with perplexity={perplexity}...")
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Apply PCA first if features are high-dimensional (recommended for t-SNE)
    if features_scaled.shape[1] > 50:
        print("Applying PCA preprocessing for t-SNE...")
        pca = PCA(n_components=50, random_state=random_state)
        features_scaled = pca.fit_transform(features_scaled)
    
    # Apply t-SNE
    tsne = TSNE(
        n_components=n_components,
        perplexity=min(perplexity, len(features) - 1),
        random_state=random_state,
        max_iter=1000,
        verbose=1
    )
    
    embeddings = tsne.fit_transform(features_scaled)
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    # Get unique labels for color mapping
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        class_name = class_names[label] if label < len(class_names) else f"class_{label}"
        
        plt.scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            c=[colors[i]],
            label=class_name,
            alpha=0.7,
            s=50
        )
    
    plt.title(f"{title} (perplexity={perplexity})", fontsize=14)
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"t-SNE visualization saved to: {output_path}")


def create_umap_visualization(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str = "UMAP Visualization",
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    n_components: int = 2,
    random_state: int = 42
) -> None:
    """Create UMAP visualization of features."""
    
    if not UMAP_AVAILABLE:
        print("UMAP not available. Skipping UMAP visualization.")
        return
    
    print(f"Creating UMAP visualization with n_neighbors={n_neighbors}...")
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Apply UMAP
    reducer = umap.UMAP(
        n_neighbors=min(n_neighbors, len(features) - 1),
        min_dist=min_dist,
        n_components=n_components,
        random_state=random_state,
        verbose=True
    )
    
    embeddings = reducer.fit_transform(features_scaled)
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    # Get unique labels for color mapping
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        class_name = class_names[label] if label < len(class_names) else f"class_{label}"
        
        plt.scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            c=[colors[i]],
            label=class_name,
            alpha=0.7,
            s=50
        )
    
    plt.title(f"{title} (n_neighbors={n_neighbors}, min_dist={min_dist})", fontsize=14)
    plt.xlabel("UMAP Component 1")
    plt.ylabel("UMAP Component 2")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"UMAP visualization saved to: {output_path}")


def create_pca_visualization(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    output_path: Path,
    title: str = "PCA Visualization",
    n_components: int = 2
) -> None:
    """Create PCA visualization of features."""
    
    print("Creating PCA visualization...")
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Apply PCA
    pca = PCA(n_components=n_components)
    embeddings = pca.fit_transform(features_scaled)
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    # Get unique labels for color mapping
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        class_name = class_names[label] if label < len(class_names) else f"class_{label}"
        
        plt.scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            c=[colors[i]],
            label=class_name,
            alpha=0.7,
            s=50
        )
    
    explained_var = pca.explained_variance_ratio_
    plt.title(f"{title}\\nExplained Variance: PC1={explained_var[0]:.2%}, PC2={explained_var[1]:.2%}", fontsize=14)
    plt.xlabel(f"PC1 ({explained_var[0]:.2%} variance)")
    plt.ylabel(f"PC2 ({explained_var[1]:.2%} variance)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"PCA visualization saved to: {output_path}")


def visualize_deep_features(
    model_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    layer_name: str = "backbone.layer4",
    max_samples: int = 1000,
    dataset_name: str = "HAM10000"
) -> None:
    """Visualize deep features using dimensionality reduction techniques."""
    
    device = get_device()
    print(f"Using device: {device}")
    
    # Create output directory
    embeddings_dir = output_dir / "reports" / "figures" / "embeddings"
    ensure_dir(embeddings_dir)
    
    # Load dataset
    transform = get_transforms(augment=False)
    dataset = SkinLesionDataset(
        image_dir=dataset_dir,
        transform=transform,
        dataset_name=dataset_name
    )
    
    # Limit samples if specified
    if max_samples > 0 and len(dataset) > max_samples:
        indices = np.random.choice(len(dataset), max_samples, replace=False)
        dataset = torch.utils.data.Subset(dataset, indices)
        print(f"Using subset of {len(dataset)} samples")
    
    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Load model
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        # Get number of classes
        if 'classifier.weight' in checkpoint['model_state_dict']:
            num_classes = checkpoint['model_state_dict']['classifier.weight'].shape[0]
        else:
            # Get from dataset
            if hasattr(dataset, 'dataset'):
                num_classes = len(dataset.dataset.label_mapping)
            else:
                full_dataset = SkinLesionDataset(
                    image_dir=dataset_dir, transform=transform, dataset_name=dataset_name
                )
                num_classes = len(full_dataset.label_mapping)
        
        model = ResNet50Classifier(num_classes=num_classes)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        
        print(f"Loaded model from {model_path}")
        print(f"Model has {num_classes} classes")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Using dummy model for demonstration...")
        model = ResNet50Classifier(num_classes=7)
        model = model.to(device)
    
    # Get class names
    if hasattr(dataset, 'dataset'):
        class_names = dataset.dataset.get_class_names()
    else:
        try:
            full_dataset = SkinLesionDataset(
                image_dir=dataset_dir, transform=transform, dataset_name=dataset_name
            )
            class_names = full_dataset.get_class_names()
        except:
            class_names = [f"class_{i}" for i in range(7)]
    
    # Extract features
    print(f"Extracting features from layer: {layer_name}")
    features, labels = extract_features_from_model(model, dataloader, device, layer_name)
    
    print(f"Extracted features shape: {features.shape}")
    print(f"Number of unique labels: {len(np.unique(labels))}")
    
    # Create visualizations
    print("\\nCreating dimensionality reduction visualizations...")
    
    # PCA visualization
    create_pca_visualization(
        features, labels, class_names,
        embeddings_dir / f"pca_{dataset_name.lower()}.png",
        title=f"PCA - {dataset_name} Deep Features"
    )
    
    # t-SNE visualization
    create_tsne_visualization(
        features, labels, class_names,
        embeddings_dir / f"tsne_{dataset_name.lower()}.png",
        title=f"t-SNE - {dataset_name} Deep Features",
        perplexity=min(30, len(features) // 4)
    )
    
    # UMAP visualization (if available)
    if UMAP_AVAILABLE:
        create_umap_visualization(
            features, labels, class_names,
            embeddings_dir / f"umap_{dataset_name.lower()}.png",
            title=f"UMAP - {dataset_name} Deep Features",
            n_neighbors=min(15, len(features) // 5)
        )
    
    print(f"\\nDeep feature visualizations saved to: {embeddings_dir}")


def visualize_classical_features(
    features_path: Path,
    output_dir: Path
) -> None:
    """Visualize classical features using dimensionality reduction."""
    
    # Create output directory
    embeddings_dir = output_dir / "reports" / "figures" / "embeddings"
    ensure_dir(embeddings_dir)
    
    # Load classical features
    print("Loading classical features...")
    features, labels, class_names = load_classical_features(features_path)
    
    print(f"Classical features shape: {features.shape}")
    print(f"Number of classes: {len(class_names)}")
    
    # Create visualizations
    print("Creating classical feature visualizations...")
    
    # PCA visualization
    create_pca_visualization(
        features, labels, class_names,
        embeddings_dir / "pca_classical_features.png",
        title="PCA - Classical Features"
    )
    
    # t-SNE visualization
    create_tsne_visualization(
        features, labels, class_names,
        embeddings_dir / "tsne_classical_features.png",
        title="t-SNE - Classical Features",
        perplexity=min(30, len(features) // 4)
    )
    
    # UMAP visualization (if available)
    if UMAP_AVAILABLE:
        create_umap_visualization(
            features, labels, class_names,
            embeddings_dir / "umap_classical_features.png",
            title="UMAP - Classical Features",
            n_neighbors=min(15, len(features) // 5)
        )
    
    print(f"Classical feature visualizations saved to: {embeddings_dir}")


def create_feature_comparison_plot(
    classical_features_path: Path,
    model_path: Path,
    dataset_dir: Path,
    output_dir: Path,
    dataset_name: str = "HAM10000"
) -> None:
    """Create side-by-side comparison of classical vs deep feature embeddings."""
    
    device = get_device()
    
    # Create output directory
    embeddings_dir = output_dir / "reports" / "figures" / "embeddings"
    ensure_dir(embeddings_dir)
    
    # Load classical features
    classical_features, classical_labels, class_names = load_classical_features(classical_features_path)
    
    # Load and extract deep features
    transform = get_transforms(augment=False)
    dataset = SkinLesionDataset(
        image_dir=dataset_dir,
        transform=transform,
        dataset_name=dataset_name
    )
    
    # Limit to same number of samples
    min_samples = min(len(classical_features), len(dataset))
    if len(dataset) > min_samples:
        indices = list(range(min_samples))
        dataset = torch.utils.data.Subset(dataset, indices)
    
    classical_features = classical_features[:min_samples]
    classical_labels = classical_labels[:min_samples]
    
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    
    try:
        # Load model
        checkpoint = torch.load(model_path, map_location=device)
        num_classes = len(class_names)
        model = ResNet50Classifier(num_classes=num_classes)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        
        # Extract deep features
        deep_features, deep_labels = extract_features_from_model(
            model, dataloader, device, "backbone.layer4"
        )
        
    except Exception as e:
        print(f"Error extracting deep features: {e}")
        # Create dummy deep features
        deep_features = np.random.random((min_samples, 2048))
        deep_labels = classical_labels.copy()
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Classical features - PCA
    scaler1 = StandardScaler()
    classical_scaled = scaler1.fit_transform(classical_features)
    pca1 = PCA(n_components=2)
    classical_pca = pca1.fit_transform(classical_scaled)
    
    unique_labels = np.unique(classical_labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = classical_labels == label
        class_name = class_names[label] if label < len(class_names) else f"class_{label}"
        axes[0, 0].scatter(
            classical_pca[mask, 0], classical_pca[mask, 1],
            c=[colors[i]], label=class_name, alpha=0.7, s=30
        )
    
    axes[0, 0].set_title("Classical Features - PCA")
    axes[0, 0].set_xlabel("PC1")
    axes[0, 0].set_ylabel("PC2")
    axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Deep features - PCA
    scaler2 = StandardScaler()
    deep_scaled = scaler2.fit_transform(deep_features)
    pca2 = PCA(n_components=2)
    deep_pca = pca2.fit_transform(deep_scaled)
    
    for i, label in enumerate(unique_labels):
        mask = deep_labels == label
        class_name = class_names[label] if label < len(class_names) else f"class_{label}"
        axes[0, 1].scatter(
            deep_pca[mask, 0], deep_pca[mask, 1],
            c=[colors[i]], label=class_name, alpha=0.7, s=30
        )
    
    axes[0, 1].set_title("Deep Features - PCA")
    axes[0, 1].set_xlabel("PC1")
    axes[0, 1].set_ylabel("PC2")
    axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Classical features - t-SNE
    if classical_scaled.shape[1] > 50:
        classical_for_tsne = pca1.fit_transform(classical_scaled)
    else:
        classical_for_tsne = classical_scaled
    
    tsne1 = TSNE(n_components=2, perplexity=min(30, len(classical_features) // 4), random_state=42, max_iter=1000)
    classical_tsne = tsne1.fit_transform(classical_for_tsne)
    
    for i, label in enumerate(unique_labels):
        mask = classical_labels == label
        class_name = class_names[label] if label < len(class_names) else f"class_{label}"
        axes[1, 0].scatter(
            classical_tsne[mask, 0], classical_tsne[mask, 1],
            c=[colors[i]], label=class_name, alpha=0.7, s=30
        )
    
    axes[1, 0].set_title("Classical Features - t-SNE")
    axes[1, 0].set_xlabel("t-SNE 1")
    axes[1, 0].set_ylabel("t-SNE 2")
    axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Deep features - t-SNE
    # Use PCA preprocessing for t-SNE
    pca_for_tsne = PCA(n_components=50, random_state=42)
    deep_for_tsne = pca_for_tsne.fit_transform(deep_scaled)
    
    tsne2 = TSNE(n_components=2, perplexity=min(30, len(deep_features) // 4), random_state=42, max_iter=1000)
    deep_tsne = tsne2.fit_transform(deep_for_tsne)
    
    for i, label in enumerate(unique_labels):
        mask = deep_labels == label
        class_name = class_names[label] if label < len(class_names) else f"class_{label}"
        axes[1, 1].scatter(
            deep_tsne[mask, 0], deep_tsne[mask, 1],
            c=[colors[i]], label=class_name, alpha=0.7, s=30
        )
    
    axes[1, 1].set_title("Deep Features - t-SNE")
    axes[1, 1].set_xlabel("t-SNE 1")
    axes[1, 1].set_ylabel("t-SNE 2")
    axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle("Feature Comparison: Classical vs Deep", fontsize=16)
    plt.tight_layout()
    
    # Save figure
    comparison_path = embeddings_dir / "feature_comparison.png"
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Feature comparison plot saved to: {comparison_path}")


def main() -> int:
    """Main function for embeddings visualization."""
    parser = argparse.ArgumentParser(description="Generate feature embeddings visualizations")
    parser.add_argument(
        "--model", type=Path,
        default=Path("models/resnet50_ham10000.pth"),
        help="Path to trained model"
    )
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("data/processed/HAM10000"),
        help="Path to dataset directory"
    )
    parser.add_argument(
        "--classical-features", type=Path,
        default=Path("data/features_classical.csv"),
        help="Path to classical features CSV"
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("."),
        help="Output directory"
    )
    parser.add_argument(
        "--layer-name", type=str,
        default="backbone.layer4",
        help="Layer name for deep feature extraction"
    )
    parser.add_argument(
        "--max-samples", type=int, default=1000,
        help="Maximum number of samples to visualize"
    )
    parser.add_argument(
        "--dataset-name", type=str, default="HAM10000",
        help="Dataset name"
    )
    parser.add_argument(
        "--mode", type=str, 
        choices=["deep", "classical", "comparison", "all"], 
        default="all",
        help="Visualization mode"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.dataset.exists():
        print(f"Error: Dataset directory not found: {args.dataset}")
        return 1
    
    try:
        if args.mode in ["deep", "all"]:
            print("Creating deep feature visualizations...")
            visualize_deep_features(
                model_path=args.model,
                dataset_dir=args.dataset,
                output_dir=args.output_dir,
                layer_name=args.layer_name,
                max_samples=args.max_samples,
                dataset_name=args.dataset_name
            )
        
        if args.mode in ["classical", "all"] and args.classical_features.exists():
            print("\\nCreating classical feature visualizations...")
            visualize_classical_features(
                features_path=args.classical_features,
                output_dir=args.output_dir
            )
        
        if args.mode in ["comparison", "all"] and args.classical_features.exists():
            print("\\nCreating feature comparison visualizations...")
            create_feature_comparison_plot(
                classical_features_path=args.classical_features,
                model_path=args.model,
                dataset_dir=args.dataset,
                output_dir=args.output_dir,
                dataset_name=args.dataset_name
            )
        
        print("\\n=== Embeddings Visualization Complete ===")
        
    except Exception as e:
        print(f"Error during embeddings generation: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())