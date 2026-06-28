"""
Configuration
==============
Centralized hyperparameters and settings for the image classifier pipeline.
Edit these values to tune performance vs. speed tradeoffs.
"""

# ---------------------------------------------------------------------------
# CIFAR-10 Dataset
# ---------------------------------------------------------------------------

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

NUM_CLASSES = 10
IMAGE_SHAPE = (32, 32, 3)          # H × W × C
IMAGE_FLAT_SIZE = 32 * 32 * 3      # 3072 features when flattened

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

# Number of training samples to use. Set to None for full dataset (50,000).
# Recommended: 10000 for balanced speed/accuracy, 50000 for best results.
SUBSET_SIZE = 10000

# Test set ratio relative to subset (e.g. 10000 train → 2000 test)
TEST_RATIO = 0.2

# Random seed for reproducibility
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

# Number of PCA components to reduce to (from 3072).
# Higher = more information retained but slower SVM training.
# 150 retains ~92% variance and gives best speed/accuracy tradeoff.
PCA_COMPONENTS = 150

# ---------------------------------------------------------------------------
# SVM Model
# ---------------------------------------------------------------------------

# Regularization parameter. Smaller values = stronger regularization.
SVM_C = 1.0

# Maximum iterations for the SVM solver.
SVM_MAX_ITER = 5000

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

# Number of sample predictions to display in the grid
PREDICTION_GRID_SIZE = 16

# Number of columns in the prediction grid
PREDICTION_GRID_COLS = 4

# Figure sizes (width, height in inches)
FIGURE_SIZE_PREDICTIONS = (12, 12)
FIGURE_SIZE_CONFUSION = (10, 8)
FIGURE_SIZE_PCA = (10, 5)

# ---------------------------------------------------------------------------
# File Paths
# ---------------------------------------------------------------------------

MODEL_SAVE_DIR = "assets"
MODEL_FILENAME = "svm_cifar10_model.joblib"
SCALER_FILENAME = "scaler.joblib"
PCA_FILENAME = "pca.joblib"
