from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import cv2


class SkinLesionDataset(Dataset):
    """PyTorch Dataset for skin lesion images with labels."""
    
    def __init__(
        self,
        image_dir: Path,
        manifest_path: Optional[Path] = None,
        label_mapping: Optional[Dict[str, int]] = None,
        transform: Optional[transforms.Compose] = None,
        dataset_name: str = "HAM10000"
    ):
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.dataset_name = dataset_name
        
        # Load images and labels
        self.images = []
        self.labels = []
        self.label_names = []
        
        if manifest_path and manifest_path.exists():
            # Load from manifest CSV
            df = pd.read_csv(manifest_path)
            for _, row in df.iterrows():
                img_path = self.image_dir / row['filename']
                if img_path.exists():
                    self.images.append(img_path)
                    self.label_names.append(row['label'])
        else:
            # Scan directory structure
            self._scan_directory()
        
        # Create label mapping
        if label_mapping is None:
            unique_labels = sorted(set(self.label_names))
            self.label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
        else:
            self.label_mapping = label_mapping
        
        # Convert labels to indices
        self.labels = [self.label_mapping.get(name, 0) for name in self.label_names]
        
    def _scan_directory(self):
        """Scan directory for images and infer labels from structure."""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        # For processed images, try to infer from filename or use 'unknown'
        for img_path in self.image_dir.rglob("*"):
            if img_path.suffix.lower() in image_extensions:
                self.images.append(img_path)
                
                # Try to infer label from filename or parent directory
                label = self._infer_label_from_path(img_path)
                self.label_names.append(label)
    
    def _infer_label_from_path(self, img_path: Path) -> str:
        """Infer label from image path using directory structure or filename hints."""
        # Prefer parent directory as class label if it looks like a class folder
        parent_name = img_path.parent.name.lower()
        if parent_name not in {self.image_dir.name.lower(), 'images', 'imgs', 'img', 'train', 'val', 'valid', 'validation', 'test'}:
            return img_path.parent.name

        # Dataset-specific fallbacks
        if self.dataset_name == "HAM10000":
            # Try to infer from filename conventions or higher-level parent
            # Many processed layouts are: .../HAM10000/<class>/<image>.jpg
            # If not available, try grandparent
            if img_path.parent.parent != self.image_dir:
                gp = img_path.parent.parent
                if gp.is_dir() and gp.name.lower() not in {self.image_dir.name.lower(), 'images'}:
                    return gp.name
            # As a last resort, mark unknown
            return "unknown"
        else:
            # For SD-198, try to find original class directory by matching filename in raw tree
            stem = img_path.stem.replace('_proc', '')
            project_root = img_path.parents[3] if len(img_path.parents) >= 3 else Path(".")
            raw_dir = project_root / "data" / "raw" / self.dataset_name / "images"
            if raw_dir.exists():
                for class_dir in raw_dir.iterdir():
                    if class_dir.is_dir():
                        for ext in ['.jpg', '.jpeg', '.png']:
                            if (class_dir / f"{stem}{ext}").exists():
                                return class_dir.name
            return "unknown"
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_names(self) -> List[str]:
        """Get list of class names."""
        return list(self.label_mapping.keys())


def get_transforms(image_size: Tuple[int, int] = (224, 224), augment: bool = False) -> transforms.Compose:
    """Get image transforms for training or evaluation."""
    if augment:
        return transforms.Compose([
            transforms.Resize((image_size[0] + 32, image_size[1] + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def get_quick_subset(dataset: Dataset, n_per_class: int = 50, seed: int = 42) -> Dataset:
    """Get a balanced subset of the dataset for quick experiments."""
    if not hasattr(dataset, 'labels') or not hasattr(dataset, 'label_mapping'):
        # If no labels available, return random subset
        random.seed(seed)
        indices = random.sample(range(len(dataset)), min(n_per_class * 5, len(dataset)))
        return Subset(dataset, indices)
    
    # Group indices by class
    class_indices = {}
    for idx, label in enumerate(dataset.labels):
        if label not in class_indices:
            class_indices[label] = []
        class_indices[label].append(idx)
    
    # Sample from each class
    selected_indices = []
    random.seed(seed)
    
    for label, indices in class_indices.items():
        if len(indices) <= n_per_class:
            selected_indices.extend(indices)
        else:
            selected_indices.extend(random.sample(indices, n_per_class))
    
    return Subset(dataset, selected_indices)


def load_classical_features(features_path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load classical features from CSV file."""
    df = pd.read_csv(features_path)
    
    # Extract feature columns (skip filename, dataset, label)
    feature_cols = [col for col in df.columns 
                   if col not in ['filename', 'dataset', 'label']]
    
    features = df[feature_cols].values
    labels = df['label'].values
    
    # Create label mapping
    unique_labels = sorted(set(labels))
    label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
    y = np.array([label_mapping[label] for label in labels])
    
    return features, y, unique_labels


def create_dataloaders(
    dataset: Dataset,
    batch_size: int = 32,
    train_split: float = 0.8,
    val_split: float = 0.1,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test dataloaders."""
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    
    # Shuffle indices
    random.seed(seed)
    np.random.seed(seed)
    random.shuffle(indices)
    
    # Calculate split points
    train_size = int(train_split * dataset_size)
    val_size = int(val_split * dataset_size)
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    # Create subsets
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader


def get_device() -> torch.device:
    """Get the best available device (CUDA if available, otherwise CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


def save_model_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    accuracy: float,
    filepath: Path
) -> None:
    """Save model checkpoint with metadata."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy,
    }
    torch.save(checkpoint, filepath)


def load_model_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    filepath: Path
) -> Dict[str, Union[int, float]]:
    """Load model checkpoint."""
    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return {
        'epoch': checkpoint['epoch'],
        'loss': checkpoint['loss'],
        'accuracy': checkpoint['accuracy']
    }