# 🩺 Skin Disease Detection (Multi-Dataset Analysis)

A Digital Image Processing (DIP) project focused on the detection and analysis of skin diseases through advanced preprocessing, feature extraction, and cross-dataset evaluation.
It integrates spatial, frequency, and morphological image processing techniques to enhance medical images and improve diagnostic accuracy.

---

## 🎯 Objectives

- Apply **DIP techniques** (spatial, frequency, and morphological processing) to enhance and analyze medical images.  
- Design a **robust classification framework** that generalizes across multiple skin disease datasets.  
- Compare **classical feature-based** and **deep learning** approaches for lesion classification.  
- Interpret and visualize results with reproducible, well-documented pipelines.

---

## 🧩 Datasets

### 1. HAM10000  
- **Source:** [Kaggle – Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)  
- **Type:** Dermatoscopic images (10,015 total)  
- **Classes:** 7 pigmented skin lesion types  
- **Purpose:** Used for training and validation of baseline models  

### 2. SD-198  
- **Source:** [Hugging Face – SD-198 Dataset](https://huggingface.co/datasets/resyhgerwshshgdfghsdfgh/SD-198)  
- **Type:** Clinical photographs (6,584 images)  
- **Classes:** 198 skin disease categories  
- **Purpose:** Used for cross-dataset testing and model generalization evaluation  

---

## ⚙️ Project Structure

skin-disease-detection/
├─ data/
│ ├─ raw/ # Original downloaded datasets
│ ├─ processed/ # Preprocessed and enhanced images
│ └─ features_classical.csv # GLCM, color histograms, etc.
├─ models/ # Saved model checkpoints
├─ notebooks/ # Jupyter notebooks for experiments
├─ reports/
│ └─ figures/ # All generated visual outputs
├─ src/
│ ├─ data/ # Data loaders & management scripts
│ ├─ features/ # Feature extraction utilities
│ ├─ preprocess/ # Preprocessing and enhancement scripts
│ └─ utils/ # Helper modules and shared functions
├─ .gitignore
├─ DATA_LICENSES.md
├─ requirements.txt
└─ README.md

---

## 🧠 Methodology Overview

| Stage | Description | Status |
|:------|:-------------|:--------|
| **1. Data Integrity Check** | Verified file formats, sizes, and class distribution; handled imbalance and corrupt files. | ✅ Completed |
| **2. Preprocessing (Spatial Domain)** | Applied resizing, color normalization, CLAHE histogram equalization, and denoising using median filter. | ✅ Completed |
| **3. Frequency Domain Filtering** | Demonstrated FFT-based low-pass and high-pass filters for noise reduction and edge enhancement. | ✅ Completed |
| **4. Morphological Processing** | Performed dilation, erosion, and edge detection (Canny/Sobel) for lesion boundary refinement. | ✅ Completed |
| **5. Classical Feature Extraction** | Computed GLCM texture metrics, color histograms, and basic shape descriptors. | ✅ Completed |
| **6. Modeling (Classical + Deep)** | Compare GLCM + SVM with ResNet50 fine-tuning on HAM10000. | ⏳ Next |
| **7. Cross-Dataset Evaluation** | Evaluate HAM10000-trained model on SD-198 for generalization. | ⏳ Later |

---

## 🧰 Technologies & Libraries Used

- **Core DIP:** OpenCV · scikit-image  
- **Feature Extraction & ML:** scikit-learn · pandas · numpy  
- **Deep Learning (planned):** PyTorch · torchvision  
- **Augmentation:** albumentations  
- **Visualization:** matplotlib · seaborn · JupyterLab  

> These tools were chosen to directly support the **Digital Image Processing course objectives**, integrating classical image analysis with modern computational techniques.

---