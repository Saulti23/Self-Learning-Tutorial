# AI in Healthcare HW5 - Clean Codebase

**Multimodal Fusion for Chest X-ray Triage on IU-CXR Dataset**

## 🎯 What This Is

This is a **minimal, production-ready** version of the AI in Healthcare project that demonstrates:
- **Image-only** classification (ResNet-50 on chest X-rays)
- **Text-only** classification (TF-IDF and CXR-BERT on radiology reports)
- **Early fusion** (concatenating image + text features)
- **Late fusion** (stacking predictions)

## 📁 Project Structure

```
final_cleaned_codebase/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
├── src/                         # Core modules
│   ├── __init__.py
│   ├── datasets.py              # PyTorch Dataset classes
│   ├── models.py                # Model architectures
│   └── utils.py                 # Metrics and training helpers
├── scripts/                     # Data preparation
│   ├── download_dataset.py      # Download IU-CXR from Kaggle
│   ├── parse_iu_cxr_csv.py      # Parse CSV reports
│   └── create_binary_labels.py  # Create labels and splits
└── notebooks/                   # Training notebooks
    ├── 01_data_exploration.ipynb
    ├── 02_train_image_baseline.ipynb
    ├── 03_train_text_tfidf.ipynb
    ├── 04_train_text_transformer.ipynb
    ├── 05_train_fusion_early.ipynb
    ├── 06_train_fusion_late.ipynb
    └── 07_results_comparison.ipynb
```

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data
```bash
# Download dataset (requires Kaggle API credentials)
python scripts/download_dataset.py

# Parse reports and create labels
python scripts/parse_iu_cxr_csv.py
python scripts/create_binary_labels.py
```

### 3. Train Models
```bash
# Start Jupyter
jupyter notebook notebooks/

# Run notebooks in order:
# 1. 01_data_exploration.ipynb - Explore the dataset
# 2. 02_train_image_baseline.ipynb - Train image-only model
# 3. 03_train_text_tfidf.ipynb - Train TF-IDF text model
# 4. 04_train_text_transformer.ipynb - Train transformer text model
# 5. 05_train_fusion_early.ipynb - Train early fusion model
# 6. 06_train_fusion_late.ipynb - Train late fusion model
# 7. 07_results_comparison.ipynb - Compare all models
```

## 📊 Expected Results

| Model | Expected AUROC | Notes |
|-------|---------------|-------|
| Image-only (ResNet-50) | 0.70-0.75 | Good baseline |
| Text-only (TF-IDF) | 0.60-0.65 | Simple, interpretable |
| Text-only (Transformer) | 0.68-0.73 | Better than TF-IDF |
| Early Fusion | 0.75-0.80 | Best performance |
| Late Fusion | 0.73-0.78 | Simpler than early |

## 🔧 Key Features

### Data Leakage Prevention
- **Labels**: Generated from Findings + Impression sections
- **Model inputs**: Only Indication + Comparison sections
- This prevents models from simply reading the diagnosis

### Class Imbalance Handling
- Uses `pos_weight` in PyTorch's `BCEWithLogitsLoss`
- Uses `class_weight='balanced'` in scikit-learn models

### Reproducible Splits
- Grouped by `report_id` to prevent leakage from duplicate images
- Fixed random seeds for reproducibility

## 📋 Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- Kaggle account and API credentials
- ~2GB disk space for dataset

## 🎓 Learning Objectives

- Implement leakage-aware labeling in clinical AI
- Compare early vs. late fusion for multimodal learning
- Handle class imbalance in medical datasets
- Train domain-specific language models (CXR-BERT)
- Evaluate models using medical imaging metrics (AUROC, AUPRC)

## 📚 Dataset: IU-CXR

- **Source**: Indiana University Chest X-ray dataset from Open-i (NLM)
- **Size**: 7,470 chest X-ray images, 3,955 radiology reports
- **Format**: Four report sections (Indication, Comparison, Findings, Impression)
- **License**: De-identified data for research use

## 🔗 References

- **IU-CXR**: https://openi.nlm.nih.gov/
- **CXR-BERT**: microsoft/BiomedVLP-CXR-BERT-general
- **CheXpert**: https://github.com/stanfordmlgroup/chexpert-labeler

---

**Note**: This is a minimal, clean version containing only the essential files needed to run the complete AI in Healthcare project. All unnecessary files have been removed for clarity and maintainability.