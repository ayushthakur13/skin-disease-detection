from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline

from src.utils.data_utils import load_classical_features
from src.utils.plot_utils import (
    save_confusion_matrix, save_classification_report,
    save_feature_importance_plot, save_dataset_distribution
)
from src.utils.io_utils import ensure_dir


def train_classical_models(
    features_path: Path,
    output_dir: Path,
    quick_run: bool = False,
    test_size: float = 0.2,
    random_state: int = 42
) -> Dict[str, Dict[str, float]]:
    """Train and evaluate classical ML models on extracted features."""
    
    # Load features
    print("Loading classical features...")
    X, y, class_names = load_classical_features(features_path)
    
    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features")
    print(f"Classes: {class_names}")
    
    # Create output directories
    models_dir = output_dir.parent / "models"
    reports_dir = output_dir / "reports"
    figures_dir = reports_dir / "figures"
    ensure_dir(models_dir)
    ensure_dir(reports_dir)
    ensure_dir(figures_dir)
    
    # Filter classes with too few samples (need at least 2 for stratification)
    unique_labels, label_counts = np.unique(y, return_counts=True)
    valid_labels = unique_labels[label_counts >= 2]
    
    if len(valid_labels) < len(unique_labels):
        print(f"Filtering classes with < 2 samples. Keeping {len(valid_labels)}/{len(unique_labels)} classes")
        valid_mask = np.isin(y, valid_labels)
        X = X[valid_mask]
        y = y[valid_mask]
        
        # Update class names to match filtered classes
        class_names = [class_names[i] for i in valid_labels]
        
        # Re-map labels to be contiguous (0, 1, 2, ...)
        label_mapping = {old_label: new_label for new_label, old_label in enumerate(valid_labels)}
        y = np.array([label_mapping[label] for label in y])
    
    # Split data with stratification
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError:
        # If stratification still fails, split without stratification
        print("Warning: Using random split instead of stratified split")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Save dataset distribution
    save_dataset_distribution(
        y, class_names, figures_dir / "classical_dataset_distribution.png"
    )
    
    results = {}
    
    # Train Random Forest
    print("\nTraining Random Forest...")
    rf_model, rf_metrics = train_random_forest(
        X_train, y_train, X_test, y_test, class_names, 
        models_dir, figures_dir, quick_run
    )
    results['RandomForest'] = rf_metrics
    
    # Train SVM
    print("\nTraining SVM...")
    svm_model, svm_metrics = train_svm(
        X_train, y_train, X_test, y_test, class_names,
        models_dir, figures_dir, quick_run
    )
    results['SVM'] = svm_metrics
    
    # Save combined results
    save_combined_results(results, reports_dir, figures_dir)
    
    return results


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list,
    models_dir: Path,
    figures_dir: Path,
    quick_run: bool = True
) -> Tuple[RandomForestClassifier, Dict[str, float]]:
    """Train Random Forest classifier."""
    
    if quick_run:
        # Quick parameters for fast execution
        param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [None, 10],
            'min_samples_split': [2, 5]
        }
        cv_folds = 3
    else:
        # More comprehensive parameters
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        cv_folds = 5
    
    # Grid search with cross-validation
    rf = RandomForestClassifier(random_state=42, class_weight='balanced')
    grid_search = GridSearchCV(
        rf, param_grid, cv=cv_folds, scoring='f1_macro', n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    best_rf = grid_search.best_estimator_
    
    print(f"Best RF parameters: {grid_search.best_params_}")
    
    # Predictions
    y_pred = best_rf.predict(X_test)
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, class_names)
    
    # Save model
    model_path = models_dir / "random_forest_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(best_rf, f)
    
    print(f"Saved Random Forest model to {model_path}")
    
    # Save visualizations
    save_confusion_matrix(
        y_test, y_pred, class_names,
        figures_dir / "rf_confusion_matrix.png",
        title="Random Forest Confusion Matrix"
    )
    
    # Feature importance
    feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]  # Generic names
    save_feature_importance_plot(
        feature_names, best_rf.feature_importances_,
        figures_dir / "rf_feature_importance.png",
        title="Random Forest Feature Importance"
    )
    
    # Save classification report
    save_classification_report(
        y_test, y_pred, class_names,
        figures_dir.parent / "rf_classification_report.txt",
        title="Random Forest Classification Report"
    )
    
    return best_rf, metrics


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list,
    models_dir: Path,
    figures_dir: Path,
    quick_run: bool = True
) -> Tuple[Pipeline, Dict[str, float]]:
    """Train SVM classifier with scaling."""
    
    if quick_run:
        # Quick parameters
        param_grid = {
            'svm__C': [0.1, 1.0, 10.0],
            'svm__kernel': ['rbf', 'linear']
        }
        cv_folds = 3
    else:
        # More comprehensive parameters
        param_grid = {
            'svm__C': [0.1, 1.0, 10.0, 100.0],
            'svm__kernel': ['rbf', 'linear', 'poly'],
            'svm__gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
        }
        cv_folds = 5
    
    # Create pipeline with scaling
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(random_state=42, class_weight='balanced', probability=True))
    ])
    
    # Grid search
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=cv_folds, scoring='f1_macro', n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    best_svm = grid_search.best_estimator_
    
    print(f"Best SVM parameters: {grid_search.best_params_}")
    
    # Predictions
    y_pred = best_svm.predict(X_test)
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, class_names)
    
    # Save model
    model_path = models_dir / "svm_model.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(best_svm, f)
    
    print(f"Saved SVM model to {model_path}")
    
    # Save visualizations
    save_confusion_matrix(
        y_test, y_pred, class_names,
        figures_dir / "svm_confusion_matrix.png",
        title="SVM Confusion Matrix"
    )
    
    # Save classification report
    save_classification_report(
        y_test, y_pred, class_names,
        figures_dir.parent / "svm_classification_report.txt",
        title="SVM Classification Report"
    )
    
    return best_svm, metrics


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list
) -> Dict[str, float]:
    """Calculate comprehensive metrics."""
    # Get unique classes present in the test set
    unique_classes_in_test = np.unique(np.concatenate([y_true, y_pred]))
    present_class_names = [class_names[i] for i in unique_classes_in_test if i < len(class_names)]
    
    # Use labels parameter to specify which classes to include in the report
    report_dict = classification_report(
        y_true, y_pred, 
        target_names=present_class_names,
        labels=unique_classes_in_test,
        output_dict=True,
        zero_division=0
    )
    
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': report_dict['macro avg']['precision'],
        'recall': report_dict['macro avg']['recall'],
        'f1-score': report_dict['macro avg']['f1-score']
    }


def save_combined_results(
    results: Dict[str, Dict[str, float]],
    reports_dir: Path,
    figures_dir: Path
) -> None:
    """Save combined results and comparison."""
    
    # Save metrics summary
    metrics_file = reports_dir / "classical_metrics.txt"
    with open(metrics_file, 'w') as f:
        f.write("Classical Models Performance Summary\n")
        f.write("=====================================\n\n")
        
        for model_name, metrics in results.items():
            f.write(f"{model_name}:\n")
            f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
            f.write(f"  Precision: {metrics['precision']:.4f}\n")
            f.write(f"  Recall: {metrics['recall']:.4f}\n")
            f.write(f"  F1-Score: {metrics['f1-score']:.4f}\n\n")
    
    print(f"Saved metrics summary to {metrics_file}")
    
    # Create comparison chart
    from src.utils.plot_utils import save_model_comparison_chart
    
    save_model_comparison_chart(
        results, figures_dir / "classical_models_comparison.png",
        title="Classical Models Performance Comparison"
    )


def load_trained_model(model_path: Path) -> object:
    """Load a trained classical model."""
    with open(model_path, 'rb') as f:
        return pickle.load(f)


def predict_with_classical_model(
    model: object,
    features: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Make predictions with a trained classical model."""
    predictions = model.predict(features)
    probabilities = None
    
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(features)
    elif hasattr(model, 'decision_function'):
        # For SVM, convert decision function to probabilities
        scores = model.decision_function(features)
        if len(scores.shape) == 1:  # Binary classification
            probabilities = np.column_stack([1 - scores, scores])
        else:  # Multi-class
            probabilities = scores
    
    return predictions, probabilities


def main() -> int:
    """Main function for classical model training."""
    parser = argparse.ArgumentParser(description="Train classical ML models")
    parser.add_argument(
        "--features-path", type=Path, 
        default=Path("data/features_classical.csv"),
        help="Path to classical features CSV"
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("."),
        help="Output directory"
    )
    parser.add_argument(
        "--quick-run", action="store_true",
        help="Use quick parameters for fast execution"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Test set size (default: 0.2)"
    )
    
    args = parser.parse_args()
    
    if not args.features_path.exists():
        print(f"Error: Features file not found: {args.features_path}")
        return 1
    
    # Train models
    results = train_classical_models(
        args.features_path,
        args.output_dir,
        args.quick_run,
        args.test_size
    )
    
    # Print summary
    print("\n=== Training Complete ===\n")
    for model_name, metrics in results.items():
        print(f"{model_name}:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1-Score: {metrics['f1-score']:.4f}")
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
