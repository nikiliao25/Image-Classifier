#!/usr/bin/env python3
"""
Image Classifier with Machine Learning
========================================
Entry point — runs the full classification pipeline:
    1. Load CIFAR-10 data
    2. Preprocess images (normalize → standardize → PCA)
    3. Train SVM classifier
    4. Evaluate on test set
    5. Visualize predictions and metrics

Usage:
    python main.py
"""

import sys
import os

# Add project directories to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "configs"))

from config import (
    CIFAR10_CLASSES, SUBSET_SIZE, TEST_RATIO, RANDOM_SEED,
    PCA_COMPONENTS, SVM_C, SVM_MAX_ITER,
    PREDICTION_GRID_SIZE, PREDICTION_GRID_COLS,
    FIGURE_SIZE_PREDICTIONS, FIGURE_SIZE_CONFUSION, FIGURE_SIZE_PCA,
)
from data.loader import load_cifar10
from data.preprocessor import ImagePreprocessor
from model.classifier import SVMClassifier
from model.evaluator import ModelEvaluator
from visualization.predictions import plot_predictions
from visualization.metrics import plot_confusion_matrix, plot_pca_variance
from utils.io_helpers import save_pipeline


def main():
    print("=" * 60)
    print("  Image Classifier with Machine Learning")
    print("  CIFAR-10  •  SVM  •  scikit-learn")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load Data
    # ------------------------------------------------------------------
    X_train, y_train, X_test, y_test = load_cifar10(
        subset_size=SUBSET_SIZE,
        test_ratio=TEST_RATIO,
        random_seed=RANDOM_SEED,
    )

    # Keep raw copies for visualization (before preprocessing)
    X_test_raw = X_test.copy()

    # ------------------------------------------------------------------
    # 2. Preprocess
    # ------------------------------------------------------------------
    preprocessor = ImagePreprocessor(
        n_components=PCA_COMPONENTS,
        random_seed=RANDOM_SEED,
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # ------------------------------------------------------------------
    # 3. Train SVM
    # ------------------------------------------------------------------
    classifier = SVMClassifier(
        C=SVM_C,
        max_iter=SVM_MAX_ITER,
        random_seed=RANDOM_SEED,
    )

    classifier.train(X_train_proc, y_train)

    # ------------------------------------------------------------------
    # 4. Evaluate
    # ------------------------------------------------------------------
    y_pred = classifier.predict(X_test_proc)

    evaluator = ModelEvaluator(class_names=CIFAR10_CLASSES)
    eval_result = evaluator.evaluate(y_test, y_pred)
    evaluator.print_report(eval_result)

    # ------------------------------------------------------------------
    # 5. Save Pipeline (optional)
    # ------------------------------------------------------------------
    save_pipeline(classifier, preprocessor, save_dir="assets")

    # ------------------------------------------------------------------
    # 6. Visualize
    # ------------------------------------------------------------------
    print("\nDisplaying prediction visualization...")
    print("  (Close each plot window to continue)")

    plot_predictions(
        X_raw=X_test_raw,
        y_true=y_test,
        y_pred=y_pred,
        class_names=CIFAR10_CLASSES,
        n_samples=PREDICTION_GRID_SIZE,
        n_cols=PREDICTION_GRID_COLS,
        figsize=FIGURE_SIZE_PREDICTIONS,
    )

    print("\nDisplaying confusion matrix...")
    plot_confusion_matrix(
        confusion_mat=eval_result.confusion_matrix,
        class_names=CIFAR10_CLASSES,
        figsize=FIGURE_SIZE_CONFUSION,
    )

    print("\nDisplaying PCA variance analysis...")
    plot_pca_variance(
        explained_variance_ratio=preprocessor.pca.explained_variance_ratio_,
        figsize=FIGURE_SIZE_PCA,
    )

    print("\n✓ Pipeline complete. Close all plot windows to exit.")


if __name__ == "__main__":
    main()
