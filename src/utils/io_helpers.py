"""
I/O Helpers
============
Utilities for saving and loading trained models and preprocessing
pipelines using joblib serialization.
"""

import os
from pathlib import Path

import joblib


def save_model(model, filepath: str) -> None:
    """
    Save a trained model to disk.

    Args:
        model: Any sklearn-compatible model object.
        filepath: Destination file path (e.g. 'assets/model.joblib').
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"  Model saved: {filepath} ({size_mb:.1f} MB)")


def load_model(filepath: str):
    """
    Load a model from disk.

    Args:
        filepath: Path to the saved model file.

    Returns:
        The deserialized model object.

    Raises:
        FileNotFoundError: If the model file doesn't exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")

    model = joblib.load(filepath)
    print(f"  Model loaded: {filepath}")
    return model


def save_pipeline(classifier, preprocessor, save_dir: str = "assets") -> None:
    """
    Save the full pipeline (classifier + preprocessor components).

    Args:
        classifier: Trained SVMClassifier instance.
        preprocessor: Fitted ImagePreprocessor instance.
        save_dir: Directory to save files in.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    print("\nSaving pipeline...")
    save_model(classifier.model, os.path.join(save_dir, "svm_model.joblib"))
    save_model(preprocessor.scaler, os.path.join(save_dir, "scaler.joblib"))
    save_model(preprocessor.pca, os.path.join(save_dir, "pca.joblib"))


def load_pipeline(save_dir: str = "assets") -> tuple:
    """
    Load the full pipeline from disk.

    Args:
        save_dir: Directory containing saved pipeline files.

    Returns:
        Tuple of (svm_model, scaler, pca).
    """
    print("\nLoading pipeline...")
    svm_model = load_model(os.path.join(save_dir, "svm_model.joblib"))
    scaler = load_model(os.path.join(save_dir, "scaler.joblib"))
    pca = load_model(os.path.join(save_dir, "pca.joblib"))

    return svm_model, scaler, pca
