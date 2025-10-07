# Robust Skin Disease Detection (Phase-2)

This project builds a robust dermatological lesion classifier using HAM10000 and SD-198 datasets. It includes reproducible data pipelines, baseline and transfer learning models, and thorough evaluation/robustness reporting.

## Datasets
- HAM10000: Dermatoscopic images of common pigmented skin lesions.
- SD-198: Image collection covering 198 skin disease categories.

## Deliverables
- Reproducible data ingestion and preprocessing under `data/` and `src/`.
- Clear dataset licensing summary in `DATA_LICENSES.md`.
- Baseline and transfer learning models with training/eval scripts under `src/` and `scripts/`.
- Logged training runs and checkpoints under `logs/` and `models/`.
- Reports with metrics, confusion matrices, ROC/PR curves under `reports/`.
- Environment reproducibility via `requirements.txt`.