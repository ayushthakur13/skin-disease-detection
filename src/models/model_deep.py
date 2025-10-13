from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.models as models
from torchvision import transforms
import numpy as np
from tqdm import tqdm

from src.utils.data_utils import (
    SkinLesionDataset, get_transforms, get_quick_subset, 
    create_dataloaders, get_device, save_model_checkpoint
)
from src.utils.plot_utils import save_training_curves, save_confusion_matrix, save_classification_report
from src.utils.io_utils import ensure_dir


class ResNet50Classifier(nn.Module):
    """ResNet50 model for skin lesion classification."""
    
    def __init__(self, num_classes: int, pretrained: bool = True, freeze_backbone: bool = True):
        super(ResNet50Classifier, self).__init__()
        
        # Load pretrained ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Freeze backbone layers if specified
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Replace classifier head
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
    
    def unfreeze_backbone(self, layers_to_unfreeze: int = 2):
        """Unfreeze the last few layers of the backbone for fine-tuning."""
        # Get all the children modules
        children = list(self.backbone.children())
        
        # Unfreeze the last few layers (excluding the fc layer we replaced)
        for child in children[-layers_to_unfreeze-1:-1]:  # -1 to exclude fc layer
            for param in child.parameters():
                param.requires_grad = True


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int
) -> Tuple[float, float]:
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1} - Training')
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{running_loss/(batch_idx+1):.4f}',
            'Acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc


def validate_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Validate for one epoch."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f'Epoch {epoch+1} - Validation')
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            loss = criterion(output, target)
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
            pbar.set_postfix({
                'Loss': f'{running_loss/(len(all_predictions)//data.size(0)):.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc, np.array(all_predictions), np.array(all_targets)


def train_resnet50(
    dataset_dir: Path,
    output_dir: Path,
    num_epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    quick_run: bool = False,
    dataset_name: str = "HAM10000"
) -> Dict[str, float]:
    """Train ResNet50 model on skin lesion dataset."""
    
    device = get_device()
    print(f"Using device: {device}")
    
    # Create output directories
    models_dir = output_dir.parent / "models"
    reports_dir = output_dir / "reports"
    figures_dir = reports_dir / "figures"
    ensure_dir(models_dir)
    ensure_dir(reports_dir)
    ensure_dir(figures_dir)
    
    # Create dataset
    print("Loading dataset...")
    train_transform = get_transforms(augment=True)
    val_transform = get_transforms(augment=False)
    
    # Load full dataset first
    full_dataset = SkinLesionDataset(
        image_dir=dataset_dir,
        transform=train_transform,
        dataset_name=dataset_name
    )
    
    print(f"Full dataset size: {len(full_dataset)}")
    print(f"Classes: {full_dataset.get_class_names()}")
    
    # Get quick subset if requested
    if quick_run:
        dataset = get_quick_subset(full_dataset, n_per_class=50)
        print(f"Using quick subset: {len(dataset)} samples")
    else:
        dataset = full_dataset
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_dataloaders(
        dataset, batch_size=batch_size, seed=42
    )
    
    # Update validation dataset transforms
    if hasattr(val_loader.dataset, 'dataset'):
        val_loader.dataset.dataset.transform = val_transform
        test_loader.dataset.dataset.transform = val_transform
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Get number of classes
    num_classes = len(full_dataset.label_mapping)
    print(f"Number of classes: {num_classes}")
    
    # Create model
    model = ResNet50Classifier(num_classes=num_classes, pretrained=True, freeze_backbone=True)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.backbone.fc.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # Training history
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    best_val_acc = 0.0
    best_model_path = models_dir / f"resnet50_{dataset_name.lower()}.pth"
    
    print(f"\nStarting training for {num_epochs} epochs...")
    
    # Phase 1: Train with frozen backbone
    freeze_epochs = min(num_epochs // 2, 5)
    print(f"Phase 1: Training with frozen backbone ({freeze_epochs} epochs)")
    
    for epoch in range(freeze_epochs):
        start_time = time.time()
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_acc, val_preds, val_targets = validate_epoch(
            model, val_loader, criterion, device, epoch
        )
        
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
            save_model_checkpoint(
                model, optimizer, epoch, val_loss, val_acc, best_model_path
            )
        
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1}/{freeze_epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
              f"Time: {epoch_time:.2f}s")
    
    # Phase 2: Fine-tune with unfrozen layers
    if num_epochs > freeze_epochs:
        remaining_epochs = num_epochs - freeze_epochs
        print(f"\nPhase 2: Fine-tuning with unfrozen layers ({remaining_epochs} epochs)")
        
        # Unfreeze some layers
        model.unfreeze_backbone(layers_to_unfreeze=2)
        
        # Lower learning rate for fine-tuning
        optimizer = optim.Adam(model.parameters(), lr=learning_rate * 0.1)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
        
        for epoch in range(freeze_epochs, num_epochs):
            start_time = time.time()
            
            # Train
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device, epoch
            )
            
            # Validate
            val_loss, val_acc, val_preds, val_targets = validate_epoch(
                model, val_loader, criterion, device, epoch
            )
            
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
                save_model_checkpoint(
                    model, optimizer, epoch, val_loss, val_acc, best_model_path
                )
            
            epoch_time = time.time() - start_time
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                  f"Time: {epoch_time:.2f}s")
    
    print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.4f}")
    
    # Save training curves
    save_training_curves(
        train_losses, val_losses, train_accuracies, val_accuracies,
        figures_dir / "resnet50_training_curves.png",
        title=f"ResNet50 Training Curves ({dataset_name})"
    )
    
    # Final evaluation on test set
    print("\nEvaluating on test set...")
    model.eval()
    test_predictions = []
    test_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)
            
            test_predictions.extend(predicted.cpu().numpy())
            test_targets.extend(target.cpu().numpy())
    
    test_predictions = np.array(test_predictions)
    test_targets = np.array(test_targets)
    
    # Calculate test accuracy
    test_accuracy = (test_predictions == test_targets).mean()
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Save test results
    class_names = full_dataset.get_class_names()
    save_confusion_matrix(
        test_targets, test_predictions, class_names,
        figures_dir / "resnet50_test_confusion.png",
        title=f"ResNet50 Test Confusion Matrix ({dataset_name})"
    )
    
    save_classification_report(
        test_targets, test_predictions, class_names,
        reports_dir / "resnet50_test_report.txt",
        title=f"ResNet50 Test Classification Report ({dataset_name})"
    )
    
    # Save training log
    log_file = reports_dir / "deep_training_log.txt"
    with open(log_file, 'w') as f:
        f.write(f"ResNet50 Training Log - {dataset_name}\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Total samples: {len(dataset)}\n")
        f.write(f"Number of classes: {num_classes}\n")
        f.write(f"Training epochs: {num_epochs}\n")
        f.write(f"Batch size: {batch_size}\n")
        f.write(f"Learning rate: {learning_rate}\n")
        f.write(f"Device: {device}\n")
        f.write(f"Quick run: {quick_run}\n\n")
        f.write("Training History:\n")
        for i, (tl, ta, vl, va) in enumerate(zip(train_losses, train_accuracies, val_losses, val_accuracies)):
            f.write(f"Epoch {i+1:2d}: Train Loss: {tl:.4f}, Train Acc: {ta:.4f}, "
                    f"Val Loss: {vl:.4f}, Val Acc: {va:.4f}\n")
        f.write(f"\nBest Validation Accuracy: {best_val_acc:.4f}\n")
        f.write(f"Test Accuracy: {test_accuracy:.4f}\n")
    
    print(f"Training log saved to {log_file}")
    print(f"Best model saved to {best_model_path}")
    
    return {
        'train_accuracy': train_accuracies[-1],
        'val_accuracy': val_accuracies[-1],
        'test_accuracy': test_accuracy,
        'best_val_accuracy': best_val_acc
    }


def main() -> int:
    """Main function for deep learning training."""
    parser = argparse.ArgumentParser(description="Train ResNet50 for skin lesion classification")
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
        "--epochs", type=int, default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--quick-run", action="store_true",
        help="Use quick subset for fast training"
    )
    parser.add_argument(
        "--dataset-name", type=str, default="HAM10000",
        help="Dataset name"
    )
    
    args = parser.parse_args()
    
    if not args.dataset_dir.exists():
        print(f"Error: Dataset directory not found: {args.dataset_dir}")
        return 1
    
    # Train model
    results = train_resnet50(
        args.dataset_dir,
        args.output_dir,
        args.epochs,
        args.batch_size,
        args.lr,
        args.quick_run,
        args.dataset_name
    )
    
    # Print summary
    print("\n=== Training Complete ===\n")
    print(f"Final Training Accuracy: {results['train_accuracy']:.4f}")
    print(f"Final Validation Accuracy: {results['val_accuracy']:.4f}")
    print(f"Test Accuracy: {results['test_accuracy']:.4f}")
    print(f"Best Validation Accuracy: {results['best_val_accuracy']:.4f}")
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

