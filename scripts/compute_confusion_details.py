from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix
import pandas as pd

from src.utils.data_utils import SkinLesionDataset, get_transforms, create_dataloaders, get_device
from src.models.model_deep import ResNet50Classifier
from src.utils.io_utils import ensure_dir


def compute_confusion_details(cm: np.ndarray) -> pd.DataFrame:
    # cm shape: (num_classes, num_classes)
    num_classes = cm.shape[0]
    totals = cm.sum()
    rowsum = cm.sum(axis=1)
    colsum = cm.sum(axis=0)
    tp = np.diag(cm)
    fn = rowsum - tp
    fp = colsum - tp
    tn = totals - tp - fp - fn
    df = pd.DataFrame({
        'class_idx': np.arange(num_classes),
        'TP': tp,
        'TN': tn,
        'FP': fp,
        'FN': fn
    })
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description='Compute per-class TP/TN/FP/FN for deep model on its test split')
    parser.add_argument('--model', type=Path, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--dataset-dir', type=Path, required=True, help='Processed dataset directory')
    parser.add_argument('--dataset-name', type=str, default='HAM10000')
    parser.add_argument('--output-dir', type=Path, default=Path('reports'))
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()

    device = get_device()

    # Dataset and loaders
    transform = get_transforms(augment=False)
    full_dataset = SkinLesionDataset(args.dataset_dir, transform=transform, dataset_name=args.dataset_name)
    num_classes = len(full_dataset.label_mapping)
    class_names = full_dataset.get_class_names()

    _, _, test_loader = create_dataloaders(full_dataset, batch_size=args.batch_size, seed=42)

    # Load model
    ckpt = torch.load(args.model, map_location=device)
    model = ResNet50Classifier(num_classes=num_classes)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Collect predictions
    y_true, y_pred = [], []
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            logits = model(data)
            pred = torch.argmax(F.softmax(logits, dim=1), dim=1).cpu().numpy()
            y_pred.extend(pred.tolist())
            y_true.extend(target.numpy().tolist())
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Confusion matrix and details
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    df = compute_confusion_details(cm)
    df['class_name'] = [class_names[i] if i < len(class_names) else f'class_{i}' for i in df['class_idx']]
    df = df[['class_idx','class_name','TP','TN','FP','FN']]

    # Save outputs
    out_dir = args.output_dir
    ensure_dir(out_dir)
    figures_dir = out_dir / 'figures'
    ensure_dir(figures_dir)

    csv_path = out_dir / 'tp_tn_fp_fn_per_class.csv'
    df.to_csv(csv_path, index=False)

    # Also save numpy cm
    np.save(out_dir / 'confusion_matrix.npy', cm)

    print(f'Saved per-class TP/TN/FP/FN to: {csv_path}')
    print(f'Classes: {class_names}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
