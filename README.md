# 🩺 Skin Disease Detection

End-to-end pipeline for skin lesion classification with classical ML, deep learning, feature fusion, cross-dataset evaluation, and explainability. The project is designed for clean runs, reproducibility, and clear outputs (PNG figures and text reports).

## 🎯 Overview

The system supports two complementary tracks:
- Classical ML on hand-crafted features (from `data/features_classical.csv`).
- Deep learning baseline using ResNet50 (transfer learning + fine-tuning).

Extras ✨:
- Feature Fusion (MLP over concatenated classical + deep features).
- Cross-dataset evaluation (HAM10000 → SD-198) to assess domain generalization.
- Explainability via Grad-CAM.
- Embedding visualization (PCA / t-SNE) to inspect class separability.

All generated plots are saved under `reports/figures/`, and textual metrics under `reports/`.

## 📊 Data

- `data/raw/HAM10000`: raw images and `HAM10000_metadata.csv`.
- `data/processed/HAM10000`: preprocessed images (224×224, CLAHE, light denoise), organized by class.
- `data/features_classical.csv`: classical features table (labels + numeric features).

A helper script `scripts/restructure_ham.py` organizes processed HAM10000 images into class folders using the metadata mapping (`image_id → dx`).

## 🗂️ Repository layout

```
skin-disease-detection/
├── data/
│   ├── raw/                       # Original datasets and metadata
│   ├── processed/                 # Preprocessed images
│   └── features_classical.csv     # Classical feature matrix
├── src/
│   ├── models/                    # Deep, classical, fusion, cross-dataset
│   ├── evaluation/                # Grad-CAM, embeddings, visualization suite
│   ├── preprocess/                # Preprocessing and image enhancement
│   └── utils/                     # Data loading, plotting, I/O helpers
├── scripts/                       # Small utilities (restructure, confusion details)
├── models/                        # Trained model artifacts
└── reports/                       # Text results and figures (reports/figures)
```

## 🧩 Key components

- `src/utils/data_utils.py`: Dataset class, transforms, loaders, checkpoint helpers.
- `src/utils/plot_utils.py`: Standardized plotting (confusion matrices, curves, feature importance, etc.).
- `src/preprocess/run_preprocessing.py`: Preprocess raw images → `data/processed/<dataset>`.
- `src/models/model_deep.py`: ResNet50 transfer learning with two-phase training (frozen backbone → fine-tune).
- `src/models/model_classical.py`: RandomForest & SVM with proper splitting and reporting.
- `src/models/train_fusion.py`: Extract deep features and fuse with classical features via MLP.
- `src/models/evaluate_cross_dataset.py`: Evaluate a trained model on a different dataset (domain shift).
- `src/evaluation/gradcam.py`: Grad-CAM heatmap overlays for interpretability.
- `src/evaluation/embeddings_visual.py`: PCA/t-SNE visualizations of feature space.
- `src/evaluation/visualize_results.py`: Generates consolidated PNG figures (no PDFs).
- `scripts/compute_confusion_details.py`: Exports per-class TP, TN, FP, FN for the test split.

## 🛠️ Environment

- Python: 3.13 (CPU-only setup supported)
- Core libs: PyTorch, torchvision, scikit-learn, OpenCV, matplotlib, seaborn, pandas, albumentations
- Tip (Windows): set `PYTHONPATH=.` before running modules from `src/`.

## 🚀 How to run

Create and use the project venv or call its interpreter directly.

- Install dependencies:
  ```bat
  .venv\Scripts\python -m pip install -r requirements.txt
  ```

- Deep learning (ResNet50) on processed HAM10000:
  ```bat
  set PYTHONPATH=.
  .venv\Scripts\python src\models\model_deep.py --dataset-dir data\processed\HAM10000 --output-dir . --epochs 20 --batch-size 32 --dataset-name HAM10000
  ```

- Classical ML on features CSV:
  ```bat
  set PYTHONPATH=.
  .venv\Scripts\python src\models\model_classical.py --features-path data\features_classical.csv --output-dir . --quick-run
  ```

- Feature Fusion (classical + deep features):
  ```bat
  set PYTHONPATH=.
  .venv\Scripts\python src\models\train_fusion.py --classical-features data\features_classical.csv --deep-model models\resnet50_ham10000.pth --dataset-dir data\processed\HAM10000 --output-dir . --epochs 10 --batch-size 64 --reduce-deep-dim 128 --max-samples 2000 --quick-run
  ```

- Cross-dataset evaluation (HAM10000 → SD-198):
  ```bat
  set PYTHONPATH=.
  .venv\Scripts\python src\models\evaluate_cross_dataset.py --source-model models\resnet50_ham10000.pth --target-dataset data\processed\SD-198 --output-dir . --batch-size 32 --max-samples 1000 --source-name HAM10000 --target-name SD-198
  ```

- Grad-CAM explanations:
  ```bat
  set PYTHONPATH=.
  .venv\Scripts\python src\evaluation\gradcam.py --model models\resnet50_ham10000.pth --dataset data\processed\HAM10000 --output-dir . --mode samples --num-samples 20 --dataset-name HAM10000
  ```

- Visualization suite (PNG only):
  ```bat
  set PYTHONPATH=.
  .venv\Scripts\python src\evaluation\visualize_results.py --reports-dir reports --output-dir reports
  ```

- Per-class TP/TN/FP/FN for deep model test split:
  ```bat
  set PYTHONPATH=.
  .venv\Scripts\python scripts\compute_confusion_details.py --model models\resnet50_ham10000.pth --dataset-dir data\processed\HAM10000 --dataset-name HAM10000 --output-dir reports --batch-size 128
  ```

## 📝 Notes

- All plots are PNGs under `reports/figures/`. 
- Cross-dataset accuracy is expected to be low due to domain/class mismatch; use it to analyze generalization.
- If SD-198 is not present, skip the cross-dataset command.
- To speed up experiments, use smaller `--epochs`, `--max-samples`, or the `--quick-run` flags where available.
