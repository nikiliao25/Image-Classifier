"""
Unit Tests — SVM Classifier
==============================
Tests the SVMClassifier wrapper for training, prediction, and state.

Run:  python -m pytest tests/test_classifier.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import numpy as np
from model.classifier import SVMClassifier


@pytest.fixture
def simple_data():
    """Generate linearly separable data for reliable SVM testing."""
    rng = np.random.RandomState(42)
    n_per_class = 50
    n_features = 20

    X_class0 = rng.randn(n_per_class, n_features) + 2
    X_class1 = rng.randn(n_per_class, n_features) - 2

    X = np.vstack([X_class0, X_class1])
    y = np.array([0] * n_per_class + [1] * n_per_class)

    return X, y


@pytest.fixture
def classifier():
    return SVMClassifier(C=1.0, max_iter=1000, random_seed=42)


class TestTraining:

    def test_model_trains(self, classifier, simple_data):
        X, y = simple_data
        classifier.train(X, y)
        assert classifier.is_trained

    def test_training_time_recorded(self, classifier, simple_data):
        X, y = simple_data
        classifier.train(X, y)
        assert classifier.training_time > 0

    def test_training_accuracy_high_on_separable(self, classifier, simple_data):
        X, y = simple_data
        classifier.train(X, y)
        # Linearly separable data should get high train accuracy
        assert classifier.training_accuracy > 0.9


class TestPrediction:

    def test_predict_returns_array(self, classifier, simple_data):
        X, y = simple_data
        classifier.train(X, y)
        preds = classifier.predict(X)
        assert isinstance(preds, np.ndarray)
        assert len(preds) == len(X)

    def test_predict_valid_labels(self, classifier, simple_data):
        X, y = simple_data
        classifier.train(X, y)
        preds = classifier.predict(X)
        unique_labels = set(preds)
        assert unique_labels.issubset({0, 1})

    def test_predict_before_train_raises(self, classifier, simple_data):
        X, y = simple_data
        with pytest.raises(RuntimeError, match="not been trained"):
            classifier.predict(X)

    def test_decision_function_shape(self, classifier, simple_data):
        X, y = simple_data
        classifier.train(X, y)
        decisions = classifier.decision_function(X)
        assert decisions.shape[0] == len(X)


class TestSummary:

    def test_summary_before_training(self, classifier):
        summary = classifier.get_summary()
        assert summary["is_trained"] is False
        assert summary["model_type"] == "LinearSVC"

    def test_summary_after_training(self, classifier, simple_data):
        X, y = simple_data
        classifier.train(X, y)
        summary = classifier.get_summary()
        assert summary["is_trained"] is True
        assert summary["training_time_seconds"] > 0
        assert 0.0 <= summary["training_accuracy"] <= 1.0


class TestMulticlass:

    def test_multiclass_prediction(self):
        """Test with 10 classes (like CIFAR-10)."""
        rng = np.random.RandomState(42)
        n_samples = 500
        n_features = 50
        n_classes = 10

        X = rng.randn(n_samples, n_features)
        y = rng.randint(0, n_classes, n_samples)

        clf = SVMClassifier(C=1.0, max_iter=2000, random_seed=42)
        clf.train(X, y)
        preds = clf.predict(X)

        assert len(preds) == n_samples
        assert all(0 <= p < n_classes for p in preds)
