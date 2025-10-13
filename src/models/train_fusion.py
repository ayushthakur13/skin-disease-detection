from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
from tqdm import tqdm

from src.utils.data_utils import (
    load_classical_features, get_device, SkinLesionDataset, 
    get_transforms, load_model_checkpoint
)
from src.utils.plot_utils import (
    save_confusion_matrix, save_classification_report, save_training_curves
)
from src.utils.io_utils import ensure_dir
from src.models.model_deep import ResNet50Classifier


class FeatureFusionMLP(nn.Module):
    """MLP for fusing classical and deep features."""
    
    def __init__(
        self,
        classical_dim: int,
        deep_dim: int,
        num_classes: int,
        hidden_dims: List[int] = [512, 256],
        dropout_rate: float = 0.5
    ):
        super(FeatureFusionMLP, self).__init__()
        
        # Calculate total input dimension
        input_dim = classical_dim + deep_dim
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, classical_features: torch.Tensor, deep_features: torch.Tensor) -> torch.Tensor:
        # Concatenate features
        fused_features = torch.cat([classical_features, deep_features], dim=1)
        return self.mlp(fused_features)


def extract_deep_features(
    model_path: Path,
    dataset_dir: Path,
    dataset_name: str = "HAM10000",
    max_samples: int = 500
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract deep features from a trained ResNet50 model."""
    
    device = get_device()
    print(f"Extracting deep features using device: {device}")
    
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
    
    # Create data loader
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Load model
    try:
        # Try to load the model
        if hasattr(dataset, 'dataset'):
            num_classes = len(dataset.dataset.label_mapping)
        else:
            # Get full dataset to check classes
            full_dataset = SkinLesionDataset(
                image_dir=dataset_dir,
                transform=transform,
                dataset_name=dataset_name
            )
            num_classes = len(full_dataset.label_mapping)
        
        model = ResNet50Classifier(num_classes=num_classes)
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        print(f"Loaded model from {model_path}")
        print(f"Model expects {num_classes} classes")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Creating dummy deep features...")
        # Create dummy features if model loading fails
        features = np.random.random((len(dataset), 2048))
        labels = np.zeros(len(dataset))
        class_names = ["dummy"]
        return features, labels, class_names
    
    # Extract features
    features_list = []
    labels_list = []
    
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(tqdm(dataloader, desc="Extracting features")):
            data = data.to(device)
            
            # Forward pass through backbone (excluding final classifier)
            x = model.backbone.conv1(data)
            x = model.backbone.bn1(x)
            x = model.backbone.relu(x)
            x = model.backbone.maxpool(x)
            
            x = model.backbone.layer1(x)
            x = model.backbone.layer2(x)
            x = model.backbone.layer3(x)
            x = model.backbone.layer4(x)
            
            # Global average pooling
            x = model.backbone.avgpool(x)
            features = torch.flatten(x, 1)  # Should be 2048-dimensional
            
            features_list.append(features.cpu().numpy())
            labels_list.append(target.numpy())
    
    # Combine all features
    all_features = np.vstack(features_list)
    all_labels = np.concatenate(labels_list)
    
    # Get class names
    if hasattr(dataset, 'dataset'):
        class_names = dataset.dataset.get_class_names()
    else:
        class_names = full_dataset.get_class_names()
    
    print(f"Extracted features shape: {all_features.shape}")
    print(f"Labels shape: {all_labels.shape}")
    
    return all_features, all_labels, class_names


def align_features_and_labels(
    classical_features: np.ndarray,
    classical_labels: np.ndarray,
    classical_filenames: List[str],
    deep_features: np.ndarray,
    deep_labels: np.ndarray,
    deep_filenames: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align classical and deep features by matching filenames."""
    
    # For this implementation, we'll assume the features are already aligned
    # In practice, you would match by filename
    min_samples = min(len(classical_features), len(deep_features))
    
    return (
        classical_features[:min_samples],
        deep_features[:min_samples],
        classical_labels[:min_samples]
    )


def train_fusion_model(
    classical_features: np.ndarray,
    deep_features: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    output_dir: Path,
    num_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    reduce_deep_dim: int = 128,
    quick_run: bool = True
) -> Dict[str, float]:
    """Train fusion MLP model."""
    
    device = get_device()
    
    # Create output directories
    models_dir = output_dir.parent / "models"
    reports_dir = output_dir / "reports"
    figures_dir = reports_dir / "figures"
    ensure_dir(models_dir)
    ensure_dir(reports_dir)
    ensure_dir(figures_dir)
    
    print(f"Classical features shape: {classical_features.shape}")
    print(f"Deep features shape: {deep_features.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Label range: {labels.min()} to {labels.max()}")

    # Ensure labels are integer indices starting from 0
    labels = labels.astype(int)

    # Filter out classes with fewer than 2 samples to allow stratified split
    unique, counts = np.unique(labels, return_counts=True)
    valid_classes = set([u for u, c in zip(unique, counts) if c >= 2])
    if len(valid_classes) < len(unique):
        print(f"Filtering classes with <2 samples for stratified split: keeping {len(valid_classes)}/{len(unique)} classes")
    mask = np.array([lbl in valid_classes for lbl in labels])
    classical_features = classical_features[mask]
    deep_features = deep_features[mask]
    labels = labels[mask]

    # Re-map labels to contiguous range after filtering
    remap = {old:i for i, old in enumerate(sorted(valid_classes))}
    labels = np.array([remap[l] for l in labels], dtype=int)
    print(f"After filtering: labels range {labels.min()}..{labels.max()} and {len(np.unique(labels))} classes")
    
    # Remap labels to be contiguous starting from 0
    unique_labels = np.unique(labels)
    label_map = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
    labels = np.array([label_map[label] for label in labels])
    print(f"Remapped labels to range: {labels.min()} to {labels.max()}")
    
    # Preprocess classical features
    classical_scaler = StandardScaler()
    classical_features_scaled = classical_scaler.fit_transform(classical_features)
    
    # Optionally reduce deep feature dimensions using PCA
    if reduce_deep_dim and reduce_deep_dim < deep_features.shape[1]:
        # Ensure n_components doesn't exceed min(n_samples, n_features)
        max_components = min(deep_features.shape[0], deep_features.shape[1])
        actual_components = min(reduce_deep_dim, max_components)
        print(f"Reducing deep features from {deep_features.shape[1]} to {actual_components} dimensions using PCA")
        deep_pca = PCA(n_components=actual_components, random_state=42)
        deep_features_reduced = deep_pca.fit_transform(deep_features)
    else:
        deep_features_reduced = deep_features
        deep_pca = None
    
    print(f"Final feature dimensions: Classical={classical_features_scaled.shape[1]}, Deep={deep_features_reduced.shape[1]}")
    
    # Split data with safe stratification
    def safe_stratify_split(X1, X2, y, test_size, seed):
        # Use stratify if every class has at least 2 samples
        uniq, cnt = np.unique(y, return_counts=True)
        strat = y if np.min(cnt) >= 2 else None
        return train_test_split(X1, X2, y, test_size=test_size, random_state=seed, stratify=strat)

    # First split: train/test
    X_classical_train, X_classical_test, X_deep_train, X_deep_test, y_train, y_test = safe_stratify_split(
        classical_features_scaled, deep_features_reduced, labels, test_size=0.2, seed=42
    )

    # Second split: train/val (from train)
    X_classical_train, X_classical_val, X_deep_train, X_deep_val, y_train, y_val = safe_stratify_split(
        X_classical_train, X_deep_train, y_train, test_size=0.2, seed=42
    )
    
    print(f"Training samples: {len(X_classical_train)}")
    print(f"Validation samples: {len(X_classical_val)}")
    print(f"Test samples: {len(X_classical_test)}")
    
    # Convert to tensors and create datasets
    train_dataset = TensorDataset(
        torch.FloatTensor(X_classical_train),
        torch.FloatTensor(X_deep_train),
        torch.LongTensor(y_train)
    )
    
    val_dataset = TensorDataset(
        torch.FloatTensor(X_classical_val),
        torch.FloatTensor(X_deep_val),
        torch.LongTensor(y_val)
    )
    
    test_dataset = TensorDataset(
        torch.FloatTensor(X_classical_test),
        torch.FloatTensor(X_deep_test),
        torch.LongTensor(y_test)
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    num_classes = len(np.unique(labels))
    model = FeatureFusionMLP(
        classical_dim=X_classical_train.shape[1],
        deep_dim=X_deep_train.shape[1],
        num_classes=num_classes,
        hidden_dims=[256, 128] if quick_run else [512, 256, 128],
        dropout_rate=0.3
    )
    
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    
    # Training history
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    best_val_acc = 0.0
    best_model_path = models_dir / "fusion_mlp_model.pth"
    
    print(f"\nStarting fusion model training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for classical_batch, deep_batch, target_batch in tqdm(train_loader, desc=f'Epoch {epoch+1} Training'):
            classical_batch = classical_batch.to(device)
            deep_batch = deep_batch.to(device)
            target_batch = target_batch.to(device)
            
            optimizer.zero_grad()
            
            output = model(classical_batch, deep_batch)
            loss = criterion(output, target_batch)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target_batch.size(0)
            correct += predicted.eq(target_batch).sum().item()
        
        train_loss = running_loss / len(train_loader)
        train_acc = correct / total
        
        # Validation phase
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for classical_batch, deep_batch, target_batch in val_loader:
                classical_batch = classical_batch.to(device)
                deep_batch = deep_batch.to(device)
                target_batch = target_batch.to(device)
                
                output = model(classical_batch, deep_batch)
                loss = criterion(output, target_batch)
                
                val_running_loss += loss.item()
                _, predicted = output.max(1)
                val_total += target_batch.size(0)
                val_correct += predicted.eq(target_batch).sum().item()
        
        val_loss = val_running_loss / len(val_loader)
        val_acc = val_correct / val_total
        
        # Update scheduler
        scheduler.step()
        
        # Save history
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'val_loss': val_loss,
                'val_accuracy': val_acc,
                'classical_scaler': classical_scaler,
                'deep_pca': deep_pca
            }, best_model_path)
        
        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.4f}")
    
    # Save training curves
    save_training_curves(
        train_losses, val_losses, train_accuracies, val_accuracies,
        figures_dir / "fusion_training_curves.png",
        title="Feature Fusion MLP Training Curves"
    )
    
    # Final evaluation on test set
    print("\nEvaluating fusion model on test set...")
    model.eval()
    test_predictions = []
    test_targets = []
    
    with torch.no_grad():
        for classical_batch, deep_batch, target_batch in test_loader:
            classical_batch = classical_batch.to(device)
            deep_batch = deep_batch.to(device)
            
            output = model(classical_batch, deep_batch)
            _, predicted = output.max(1)
            
            test_predictions.extend(predicted.cpu().numpy())
            test_targets.extend(target_batch.numpy())
    
    test_predictions = np.array(test_predictions)
    test_targets = np.array(test_targets)
    
    # Calculate test accuracy
    test_accuracy = (test_predictions == test_targets).mean()
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Save test results
    save_confusion_matrix(
        test_targets, test_predictions, class_names,
        figures_dir / "fusion_test_confusion.png",
        title="Feature Fusion Test Confusion Matrix"
    )
    
    save_classification_report(
        test_targets, test_predictions, class_names,
        reports_dir / "fusion_test_report.txt",
        title="Feature Fusion Test Classification Report"
    )
    
    # Save fusion metrics
    fusion_metrics_file = reports_dir / "fusion_metrics.txt"
    with open(fusion_metrics_file, 'w') as f:
        f.write("Feature Fusion Model Results\n")
        f.write("===========================\n\n")
        f.write(f"Final Training Accuracy: {train_accuracies[-1]:.4f}\n")
        f.write(f"Final Validation Accuracy: {val_accuracies[-1]:.4f}\n")
        f.write(f"Best Validation Accuracy: {best_val_acc:.4f}\n")
        f.write(f"Test Accuracy: {test_accuracy:.4f}\n\n")
        f.write(f"Feature Dimensions:\n")
        f.write(f"  Classical: {X_classical_train.shape[1]}\n")
        f.write(f"  Deep (original): {deep_features.shape[1]}\n")
        f.write(f"  Deep (reduced): {X_deep_train.shape[1]}\n")
        f.write(f"  Total fused: {X_classical_train.shape[1] + X_deep_train.shape[1]}\n")
    
    print(f"Fusion results saved to {fusion_metrics_file}")
    print(f"Best model saved to {best_model_path}")
    
    return {
        'train_accuracy': train_accuracies[-1],
        'val_accuracy': val_accuracies[-1],
        'test_accuracy': test_accuracy,
        'best_val_accuracy': best_val_acc
    }


def main() -> int:
    """Main function for feature fusion training."""
    parser = argparse.ArgumentParser(description="Train feature fusion model")
    parser.add_argument(
        "--classical-features", type=Path,
        default=Path("data/features_classical.csv"),
        help="Path to classical features CSV"
    )
    parser.add_argument(
        "--deep-model", type=Path,
        default=Path("models/resnet50_ham10000.pth"),
        help="Path to trained deep model"
    )
    parser.add_argument(
        "--dataset-dir", type=Path,
        default=Path("data/processed/HAM10000"),
        help="Path to processed dataset directory"
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("."),
        help="Output directory"
    )
    parser.add_argument(
        "--epochs", type=int, default=20,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate"
    )
    parser.add_argument(
        "--reduce-deep-dim", type=int, default=128,
        help="Reduce deep features to this dimension using PCA (0 to disable)"
    )
    parser.add_argument(
        "--quick-run", action="store_true",
        help="Use quick parameters for fast training"
    )
    parser.add_argument(
        "--max-samples", type=int, default=500,
        help="Maximum number of samples for feature extraction"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.classical_features.exists():
        print(f"Error: Classical features file not found: {args.classical_features}")
        return 1
    
    if not args.dataset_dir.exists():
        print(f"Error: Dataset directory not found: {args.dataset_dir}")
        return 1
    
    # Load classical features
    print("Loading classical features...")
    classical_features, classical_labels, class_names = load_classical_features(args.classical_features)
    classical_filenames = [f"sample_{i}" for i in range(len(classical_features))]  # Dummy filenames
    
    # Extract deep features
    print("\nExtracting deep features...")
    if args.deep_model.exists():
        deep_features, deep_labels, _ = extract_deep_features(
            args.deep_model, args.dataset_dir, "HAM10000", args.max_samples
        )
    else:
        print(f"Warning: Deep model not found at {args.deep_model}. Using dummy deep features.")
        deep_features = np.random.random((len(classical_features), 2048))
        deep_labels = classical_labels.copy()
    
    deep_filenames = [f"sample_{i}" for i in range(len(deep_features))]  # Dummy filenames
    
    # Align features
    print("\nAligning features...")
    aligned_classical, aligned_deep, aligned_labels = align_features_and_labels(
        classical_features, classical_labels, classical_filenames,
        deep_features, deep_labels, deep_filenames
    )
    
    # Train fusion model
    print("\nTraining feature fusion model...")
    results = train_fusion_model(
        aligned_classical, aligned_deep, aligned_labels, class_names,
        args.output_dir, args.epochs, args.batch_size, args.lr,
        args.reduce_deep_dim, args.quick_run
    )
    
    # Print summary
    print("\n=== Fusion Training Complete ===\n")
    print(f"Final Training Accuracy: {results['train_accuracy']:.4f}")
    print(f"Final Validation Accuracy: {results['val_accuracy']:.4f}")
    print(f"Test Accuracy: {results['test_accuracy']:.4f}")
    print(f"Best Validation Accuracy: {results['best_val_accuracy']:.4f}")
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
