from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Union
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm

from src.utils.data_utils import (
    get_device, SkinLesionDataset, get_transforms, 
    save_model_checkpoint, load_model_checkpoint
)
from src.utils.plot_utils import (
    save_confusion_matrix, save_classification_report, save_training_curves
)
from src.utils.io_utils import ensure_dir
from src.models.model_deep import ResNet50Classifier


class AdaptiveBatchNorm(nn.Module):
    """Adaptive Batch Normalization for domain adaptation."""
    
    def __init__(self, backbone: nn.Module, num_features: int):
        super(AdaptiveBatchNorm, self).__init__()
        self.backbone = backbone
        self.num_features = num_features
        
        # Create separate BN statistics for target domain
        self.target_bn_stats = nn.BatchNorm2d(num_features, affine=False, track_running_stats=True)
        
    def forward(self, x: torch.Tensor, adapt_bn: bool = False) -> torch.Tensor:
        """Forward pass with optional BN adaptation."""
        if adapt_bn:
            # Use target domain BN statistics during adaptation
            # This is a simplified version - in practice you'd need to replace
            # BN layers more carefully throughout the network
            return self.backbone(x)
        else:
            return self.backbone(x)


class CORAL:
    """Deep CORAL (Correlation Alignment) for domain adaptation."""
    
    def __init__(self, lambda_coral: float = 1.0):
        self.lambda_coral = lambda_coral
    
    def coral_loss(self, source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
        """Compute CORAL loss between source and target feature distributions."""
        # Compute covariance matrices
        def compute_covariance(features):
            features = features - features.mean(dim=0)
            cov = torch.mm(features.t(), features) / (features.size(0) - 1)
            return cov
        
        source_cov = compute_covariance(source_features)
        target_cov = compute_covariance(target_features)
        
        # Frobenius norm of difference
        loss = torch.mean(torch.pow(source_cov - target_cov, 2))
        return loss
    
    def compute_loss(
        self, 
        classifier_loss: torch.Tensor, 
        source_features: torch.Tensor, 
        target_features: torch.Tensor
    ) -> torch.Tensor:
        """Compute total loss including CORAL regularization."""
        coral_loss = self.coral_loss(source_features, target_features)
        total_loss = classifier_loss + self.lambda_coral * coral_loss
        return total_loss, coral_loss


class DomainAdaptationTrainer:
    """Trainer for domain adaptation methods."""
    
    def __init__(
        self,
        model: nn.Module,
        method: str = "coral",
        device: torch.device = None,
        lambda_coral: float = 1.0
    ):
        self.model = model
        self.method = method.lower()
        self.device = device or get_device()
        
        if self.method == "coral":
            self.coral = CORAL(lambda_coral=lambda_coral)
        
        self.model.to(self.device)
    
    def extract_features(self, data_loader: DataLoader, max_batches: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract features from data loader."""
        self.model.eval()
        features_list = []
        labels_list = []
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(data_loader):
                if max_batches and batch_idx >= max_batches:
                    break
                    
                data = data.to(self.device)
                
                # Extract features (penultimate layer)
                if hasattr(self.model, 'backbone'):
                    x = self.model.backbone.conv1(data)
                    x = self.model.backbone.bn1(x)
                    x = self.model.backbone.relu(x)
                    x = self.model.backbone.maxpool(x)
                    
                    x = self.model.backbone.layer1(x)
                    x = self.model.backbone.layer2(x)
                    x = self.model.backbone.layer3(x)
                    x = self.model.backbone.layer4(x)
                    
                    x = self.model.backbone.avgpool(x)
                    features = torch.flatten(x, 1)
                else:
                    features = self.model(data, return_features=True)
                
                features_list.append(features.cpu())
                labels_list.append(target.cpu())
        
        all_features = torch.cat(features_list, dim=0)
        all_labels = torch.cat(labels_list, dim=0)
        return all_features, all_labels
    
    def train_adaptive_bn(
        self,
        source_loader: DataLoader,
        target_loader: DataLoader,
        num_epochs: int = 10,
        learning_rate: float = 1e-4
    ) -> Dict[str, List[float]]:
        """Train with Adaptive Batch Normalization."""
        
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        history = {'train_loss': [], 'adaptation_loss': []}
        
        print(f"Training with Adaptive BN for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0
            
            # Combine source and target data
            combined_loader = zip(source_loader, target_loader)
            
            for (source_data, source_target), (target_data, _) in tqdm(combined_loader, desc=f'Epoch {epoch+1}'):
                source_data, source_target = source_data.to(self.device), source_target.to(self.device)
                target_data = target_data.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass on source data
                source_output = self.model(source_data)
                source_loss = criterion(source_output, source_target)
                
                # Forward pass on target data (no labels)
                # For AdaBN, we just run target data through to update BN stats
                _ = self.model(target_data)
                
                loss = source_loss
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches
            history['train_loss'].append(avg_loss)
            history['adaptation_loss'].append(0.0)  # No specific adaptation loss for AdaBN
            
            print(f"Epoch {epoch+1}/{num_epochs} - Loss: {avg_loss:.4f}")
        
        return history
    
    def train_coral(
        self,
        source_loader: DataLoader,
        target_loader: DataLoader,
        num_epochs: int = 10,
        learning_rate: float = 1e-4
    ) -> Dict[str, List[float]]:
        """Train with CORAL domain adaptation."""
        
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        history = {'train_loss': [], 'coral_loss': [], 'total_loss': []}
        
        print(f"Training with CORAL for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            self.model.train()
            epoch_total_loss = 0.0
            epoch_coral_loss = 0.0
            num_batches = 0
            
            # Combine source and target data
            combined_loader = zip(source_loader, target_loader)
            
            for (source_data, source_target), (target_data, _) in tqdm(combined_loader, desc=f'Epoch {epoch+1}'):
                source_data, source_target = source_data.to(self.device), source_target.to(self.device)
                target_data = target_data.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass on source data
                source_output = self.model(source_data)
                classifier_loss = criterion(source_output, source_target)
                
                # Extract features for CORAL
                with torch.no_grad():
                    source_features = self.extract_features_single_batch(source_data)
                    target_features = self.extract_features_single_batch(target_data)
                
                # Compute CORAL loss
                total_loss, coral_loss = self.coral.compute_loss(
                    classifier_loss, source_features, target_features
                )
                
                total_loss.backward()
                optimizer.step()
                
                epoch_total_loss += total_loss.item()
                epoch_coral_loss += coral_loss.item()
                num_batches += 1
            
            avg_total_loss = epoch_total_loss / num_batches
            avg_coral_loss = epoch_coral_loss / num_batches
            
            history['train_loss'].append(classifier_loss.item())
            history['coral_loss'].append(avg_coral_loss)
            history['total_loss'].append(avg_total_loss)
            
            print(f"Epoch {epoch+1}/{num_epochs} - Total Loss: {avg_total_loss:.4f}, CORAL Loss: {avg_coral_loss:.4f}")
        
        return history
    
    def extract_features_single_batch(self, data: torch.Tensor) -> torch.Tensor:
        """Extract features from a single batch."""
        if hasattr(self.model, 'backbone'):
            x = self.model.backbone.conv1(data)
            x = self.model.backbone.bn1(x)
            x = self.model.backbone.relu(x)
            x = self.model.backbone.maxpool(x)
            
            x = self.model.backbone.layer1(x)
            x = self.model.backbone.layer2(x)
            x = self.model.backbone.layer3(x)
            x = self.model.backbone.layer4(x)
            
            x = self.model.backbone.avgpool(x)
            features = torch.flatten(x, 1)
            return features
        else:
            return self.model(data, return_features=True)
    
    def evaluate(self, test_loader: DataLoader) -> Tuple[float, np.ndarray, np.ndarray]:
        """Evaluate model on test set."""
        self.model.eval()
        all_predictions = []
        all_targets = []
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                
                _, predicted = output.max(1)
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        accuracy = correct / total
        return accuracy, np.array(all_predictions), np.array(all_targets)


def run_domain_adaptation(
    source_dataset_dir: Path,
    target_dataset_dir: Path,
    model_path: Path,
    output_dir: Path,
    method: str = "coral",
    num_epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    lambda_coral: float = 1.0,
    max_samples_per_domain: int = 500
) -> Dict[str, float]:
    """Run domain adaptation experiment."""
    
    device = get_device()
    
    # Create output directories
    models_dir = output_dir.parent / "models"
    reports_dir = output_dir / "reports"
    figures_dir = reports_dir / "figures"
    ensure_dir(models_dir)
    ensure_dir(reports_dir)
    ensure_dir(figures_dir)
    
    # Load datasets
    transform = get_transforms(augment=False)
    
    source_dataset = SkinLesionDataset(
        image_dir=source_dataset_dir,
        transform=transform,
        dataset_name="HAM10000"
    )
    
    target_dataset = SkinLesionDataset(
        image_dir=target_dataset_dir,
        transform=transform,
        dataset_name="SD-198"
    )
    
    # Limit samples if specified
    if max_samples_per_domain > 0:
        if len(source_dataset) > max_samples_per_domain:
            source_indices = np.random.choice(len(source_dataset), max_samples_per_domain, replace=False)
            source_dataset = torch.utils.data.Subset(source_dataset, source_indices)
        
        if len(target_dataset) > max_samples_per_domain:
            target_indices = np.random.choice(len(target_dataset), max_samples_per_domain, replace=False)
            target_dataset = torch.utils.data.Subset(target_dataset, target_indices)
    
    # Create data loaders
    source_loader = DataLoader(source_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    target_loader = DataLoader(target_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    print(f"Source dataset size: {len(source_dataset)}")
    print(f"Target dataset size: {len(target_dataset)}")
    
    # Load pre-trained model
    try:
        # Get number of classes from source dataset
        if hasattr(source_dataset, 'dataset'):
            num_classes = len(source_dataset.dataset.label_mapping)
        else:
            # If it's a Subset, get the original dataset
            original_dataset = SkinLesionDataset(
                image_dir=source_dataset_dir,
                transform=transform,
                dataset_name="HAM10000"
            )
            num_classes = len(original_dataset.label_mapping)
        
        model = ResNet50Classifier(num_classes=num_classes)
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"Loaded model from {model_path}")
        print(f"Model has {num_classes} classes")
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Creating dummy model...")
        model = ResNet50Classifier(num_classes=2)
        checkpoint = None
    
    # Initialize domain adaptation trainer
    trainer = DomainAdaptationTrainer(
        model=model,
        method=method,
        device=device,
        lambda_coral=lambda_coral
    )
    
    # Run domain adaptation training
    if method.lower() == "adabn":
        history = trainer.train_adaptive_bn(
            source_loader, target_loader, num_epochs, learning_rate
        )
    elif method.lower() == "coral":
        history = trainer.train_coral(
            source_loader, target_loader, num_epochs, learning_rate
        )
    else:
        raise ValueError(f"Unknown method: {method}. Use 'adabn' or 'coral'.")
    
    # Evaluate on target domain
    print("\nEvaluating adapted model on target domain...")
    target_accuracy, predictions, targets = trainer.evaluate(target_loader)
    
    # Save adapted model
    adapted_model_path = models_dir / f"adapted_{method.lower()}_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'epoch': 0,
        'loss': 0.0,
        'accuracy': target_accuracy,
        'adaptation_method': method,
        'history': history
    }, adapted_model_path)
    
    print(f"Target domain accuracy: {target_accuracy:.4f}")
    
    # Save results
    save_confusion_matrix(
        targets, predictions, ["class_0", "class_1"],  # Dummy class names
        figures_dir / f"{method.lower()}_confusion.png",
        title=f"{method.upper()} Domain Adaptation Confusion Matrix"
    )
    
    save_classification_report(
        targets, predictions, ["class_0", "class_1"],
        reports_dir / f"{method.lower()}_report.txt",
        title=f"{method.upper()} Domain Adaptation Classification Report"
    )
    
    # Save training curves if available
    if 'train_loss' in history:
        epochs_range = list(range(1, len(history['train_loss']) + 1))
        if method.lower() == "coral" and 'coral_loss' in history:
            # Save CORAL-specific curves
            import matplotlib.pyplot as plt
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            ax1.plot(epochs_range, history['train_loss'], label='Classification Loss')
            ax1.plot(epochs_range, history['total_loss'], label='Total Loss')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.set_title('CORAL Training Losses')
            ax1.legend()
            ax1.grid(True)
            
            ax2.plot(epochs_range, history['coral_loss'], label='CORAL Loss', color='red')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('CORAL Loss')
            ax2.set_title('CORAL Domain Adaptation Loss')
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            plt.savefig(figures_dir / f"{method.lower()}_training_curves.png", dpi=150, bbox_inches='tight')
            plt.close()
    
    # Save domain adaptation metrics
    results_file = reports_dir / f"{method.lower()}_results.txt"
    with open(results_file, 'w') as f:
        f.write(f"{method.upper()} Domain Adaptation Results\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Method: {method.upper()}\n")
        f.write(f"Source Dataset: HAM10000 ({len(source_dataset)} samples)\n")
        f.write(f"Target Dataset: SD-198 ({len(target_dataset)} samples)\n")
        f.write(f"Adaptation Epochs: {num_epochs}\n")
        f.write(f"Learning Rate: {learning_rate}\n")
        if method.lower() == "coral":
            f.write(f"Lambda CORAL: {lambda_coral}\n")
        f.write(f"\nTarget Domain Accuracy: {target_accuracy:.4f}\n")
    
    print(f"Domain adaptation results saved to {results_file}")
    print(f"Adapted model saved to {adapted_model_path}")
    
    return {
        'target_accuracy': target_accuracy,
        'method': method,
        'num_epochs': num_epochs
    }


def main() -> int:
    """Main function for domain adaptation."""
    parser = argparse.ArgumentParser(description="Domain adaptation for skin lesion classification")
    parser.add_argument(
        "--source-dataset", type=Path,
        default=Path("data/processed/HAM10000"),
        help="Path to source dataset directory"
    )
    parser.add_argument(
        "--target-dataset", type=Path,
        default=Path("data/processed/SD-198"),
        help="Path to target dataset directory"
    )
    parser.add_argument(
        "--model", type=Path,
        default=Path("models/resnet50_ham10000.pth"),
        help="Path to pre-trained source model"
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("."),
        help="Output directory"
    )
    parser.add_argument(
        "--method", type=str, choices=["adabn", "coral"], default="coral",
        help="Domain adaptation method"
    )
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="Number of adaptation epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4,
        help="Learning rate for adaptation"
    )
    parser.add_argument(
        "--lambda-coral", type=float, default=1.0,
        help="Lambda parameter for CORAL loss"
    )
    parser.add_argument(
        "--max-samples", type=int, default=200,
        help="Maximum samples per domain (0 for no limit)"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.source_dataset.exists():
        print(f"Error: Source dataset directory not found: {args.source_dataset}")
        return 1
    
    if not args.target_dataset.exists():
        print(f"Error: Target dataset directory not found: {args.target_dataset}")
        return 1
    
    # Run domain adaptation
    results = run_domain_adaptation(
        source_dataset_dir=args.source_dataset,
        target_dataset_dir=args.target_dataset,
        model_path=args.model,
        output_dir=args.output_dir,
        method=args.method,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lambda_coral=args.lambda_coral,
        max_samples_per_domain=args.max_samples
    )
    
    # Print summary
    print("\n=== Domain Adaptation Complete ===\n")
    print(f"Method: {results['method'].upper()}")
    print(f"Target Domain Accuracy: {results['target_accuracy']:.4f}")
    print(f"Adaptation Epochs: {results['num_epochs']}")
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
