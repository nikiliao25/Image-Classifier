# Image Classifier with Machine Learning

A machine learning image classification system trained on the **CIFAR-10** dataset using **scikit-learn**. Uses a **Support Vector Machine (SVM)** pipeline with preprocessing, PCA dimensionality reduction, and comprehensive evaluation — including confusion matrices and prediction visualizations via **matplotlib**.

---

## Overview

| Feature | Description |
|---|---|
| **Dataset** | CIFAR-10 — 60,000 32×32 color images across 10 classes |
| **Model** | Support Vector Machine (LinearSVC) via scikit-learn |
| **Preprocessing** | Normalization → Standardization → PCA dimensionality reduction |
| **Evaluation** | Accuracy, precision, recall, F1-score, confusion matrix |
| **Visualization** | Prediction grid, confusion matrix heatmap, PCA variance plot |

### CIFAR-10 Classes
`airplane` · `automobile` · `bird` · `cat` · `deer` · `dog` · `frog` · `horse` · `ship` · `truck`

---

## Project Structure

```
image-classifier/
├── README.md
├── requirements.txt
├── setup.py
├── main.py                        # Entry point — run full pipeline
├── configs/
│   └── config.py                  # Hyperparameters & settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py              # CIFAR-10 download & loading
│   │   └── preprocessor.py        # Image preprocessing pipeline
│   ├── model/
│   │   ├── __init__.py
│   │   ├── classifier.py          # SVM model training & prediction
│   │   └── evaluator.py           # Metrics, classification report
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── predictions.py         # Prediction grid visualization
│   │   └── metrics.py             # Confusion matrix & charts
│   └── utils/
│       ├── __init__.py
│       └── io_helpers.py          # Model save/load utilities
├── tests/
│   ├── __init__.py
│   ├── test_preprocessor.py       # Preprocessing unit tests
│   ├── test_classifier.py         # Model training/prediction tests
│   └── test_evaluator.py          # Evaluation metrics tests
├── assets/
│   └── .gitkeep                   # Saved models & outputs go here
└── docs/
    └── how_it_works.md            # Technical explanation
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
python main.py
```

This will:
1. Download CIFAR-10 (first run only)
2. Preprocess images (normalize → standardize → PCA)
3. Train a LinearSVC classifier
4. Print accuracy & classification report
5. Display prediction visualizations and confusion matrix

### 3. Run tests

```bash
python -m pytest tests/ -v
```

---

## Configuration

Edit `configs/config.py` to adjust:

```python
SUBSET_SIZE = 5000       # Training samples (↑ for accuracy, ↓ for speed)
PCA_COMPONENTS = 100     # Dimensionality after PCA
SVM_C = 1.0              # SVM regularization parameter
SVM_MAX_ITER = 5000      # Max training iterations
```

**Performance guide:**
| Subset Size | Train Time | Expected Accuracy |
|-------------|-----------|-------------------|
| 5,000 | ~15s | ~38–42% |
| 10,000 (default) | ~1min | ~44–48% |
| 25,000 | ~5min | ~48–52% |
| 50,000 (full) | ~15min | ~50–55% |

---

## 🛠 Tech Stack

- **Python 3.8+**
- **scikit-learn** — SVM, PCA, StandardScaler, metrics
- **matplotlib** — Visualization
- **NumPy** — Array operations
- **joblib** — Model serialization

---

## License

MIT — free to use, modify, and distribute.
