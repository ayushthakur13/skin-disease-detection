from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE
import torch


def setup_plotting_style():
    """Setup consistent plotting style."""
    plt.style.use('default')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (10, 8)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 12


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: Path,
    title: str = "Confusion Matrix",
    normalize: bool = False,
    figsize: Tuple[int, int] = (10, 8)
) -> None:
    """Save confusion matrix plot."""
    setup_plotting_style()
    
    plt.figure(figsize=figsize)
    
    # Create confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    # Get unique classes present in the test set
    unique_classes_in_test = np.unique(np.concatenate([y_true, y_pred]))
    present_class_names = [class_names[i] for i in unique_classes_in_test if i < len(class_names)]
    
    # Plot heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=present_class_names,
        yticklabels=present_class_names,
        square=True
    )
    
    plt.title(title)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Ensure directory exists
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: Path,
    title: str = "Classification Report"
) -> Dict[str, float]:
    """Save classification report to text file and return metrics."""
    # Get unique classes present in the test set
    unique_classes_in_test = np.unique(np.concatenate([y_true, y_pred]))
    present_class_names = [class_names[i] for i in unique_classes_in_test if i < len(class_names)]
    
    report_dict = classification_report(
        y_true, y_pred, 
        target_names=present_class_names,
        labels=unique_classes_in_test,
        output_dict=True,
        zero_division=0
    )
    
    # Save text report
    report_text = classification_report(
        y_true, y_pred, 
        target_names=present_class_names,
        labels=unique_classes_in_test,
        zero_division=0
    )
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        f.write(f"{title}\n")
        f.write("=" * len(title) + "\n\n")
        f.write(report_text)
        f.write(f"\n\nOverall Accuracy: {report_dict['accuracy']:.4f}")
        f.write(f"\nMacro F1-Score: {report_dict['macro avg']['f1-score']:.4f}")
        f.write(f"\nWeighted F1-Score: {report_dict['weighted avg']['f1-score']:.4f}")
    
    return report_dict


def save_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    train_accuracies: List[float],
    val_accuracies: List[float],
    save_path: Path,
    title: str = "Training Curves"
) -> None:
    """Save training loss and accuracy curves."""
    setup_plotting_style()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Loss plot
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss')
    ax1.plot(epochs, val_losses, 'r-', label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, train_accuracies, 'b-', label='Training Accuracy')
    ax2.plot(epochs, val_accuracies, 'r-', label='Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_tsne_plot(
    features: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    save_path: Path,
    title: str = "t-SNE Visualization",
    figsize: Tuple[int, int] = (12, 8),
    perplexity: int = 30
) -> None:
    """Save t-SNE visualization of features."""
    setup_plotting_style()
    
    # Compute t-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    features_2d = tsne.fit_transform(features)
    
    plt.figure(figsize=figsize)
    
    # Plot each class
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        plt.scatter(
            features_2d[mask, 0],
            features_2d[mask, 1],
            c=[colors[i]],
            label=class_names[label] if label < len(class_names) else f'Class {label}',
            alpha=0.7,
            s=50
        )
    
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_feature_importance_plot(
    feature_names: List[str],
    importances: np.ndarray,
    save_path: Path,
    title: str = "Feature Importance",
    top_k: int = 20
) -> None:
    """Save feature importance plot."""
    setup_plotting_style()
    
    # Sort features by importance
    indices = np.argsort(importances)[::-1][:top_k]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    
    plt.figure(figsize=(12, 8))
    bars = plt.barh(range(len(top_features)), top_importances)
    
    # Color bars
    colors = plt.cm.viridis(np.linspace(0, 1, len(bars)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    plt.yticks(range(len(top_features)), top_features)
    plt.xlabel('Importance')
    plt.title(title)
    plt.gca().invert_yaxis()  # Highest importance at top
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_model_comparison_chart(
    model_results: Dict[str, Dict[str, float]],
    save_path: Path,
    title: str = "Model Performance Comparison"
) -> None:
    """Save model comparison bar chart."""
    setup_plotting_style()
    
    # Extract metrics
    models = list(model_results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1-score']
    
    # Prepare data
    data = []
    for model in models:
        for metric in metrics:
            if metric in model_results[model]:
                data.append({
                    'Model': model,
                    'Metric': metric.title().replace('-', ' '),
                    'Score': model_results[model][metric]
                })
    
    df = pd.DataFrame(data)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(data=df, x='Model', y='Score', hue='Metric')
    
    plt.title(title)
    plt.xlabel('Model')
    plt.ylabel('Score')
    plt.ylim(0, 1)
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Metric', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_gradcam_image(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    save_path: Path,
    title: str = "Grad-CAM Visualization",
    alpha: float = 0.4
) -> None:
    """Save Grad-CAM visualization."""
    setup_plotting_style()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(original_image)
    axes[2].imshow(heatmap, cmap='jet', alpha=alpha)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def save_dataset_distribution(
    labels: np.ndarray,
    class_names: List[str],
    save_path: Path,
    title: str = "Dataset Class Distribution"
) -> None:
    """Save dataset class distribution plot."""
    setup_plotting_style()
    
    # Count classes
    unique, counts = np.unique(labels, return_counts=True)
    
    plt.figure(figsize=(12, 8))
    bars = plt.bar(range(len(unique)), counts)
    
    # Color bars
    colors = plt.cm.tab10(np.linspace(0, 1, len(bars)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    plt.xlabel('Class')
    plt.ylabel('Number of Samples')
    plt.title(title)
    plt.xticks(range(len(unique)), [class_names[i] if i < len(class_names) else f'Class {i}' for i in unique])
    plt.xticks(rotation=45, ha='right')
    
    # Add value labels on bars
    for i, count in enumerate(counts):
        plt.text(i, count + 0.01 * max(counts), str(count), ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def create_summary_figure(
    figures_dir: Path,
    save_path: Path,
    title: str = "Experiment Summary"
) -> None:
    """Create a summary figure combining multiple plots."""
    # This would combine multiple existing plots into a single summary
    # For now, we'll create a placeholder
    setup_plotting_style()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.text(0.5, 0.5, f'{title}\n\nSee individual plots in:\n{figures_dir}', 
            ha='center', va='center', fontsize=16)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()