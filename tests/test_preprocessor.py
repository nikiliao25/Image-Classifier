"""
Unit Tests — Image Preprocessor
=================================
Tests the ImagePreprocessor pipeline for correctness.

Run:  python -m pytest tests/test_preprocessor.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import numpy as np
from data.preprocessor import ImagePreprocessor


@pytest.fixture
def sample_data():
    """Generate small synthetic image data for testing."""
    rng = np.random.RandomState(42)
    X_train = rng.randint(0, 256, (200, 3072)).astype(np.float32)
    X_test = rng.randint(0, 256, (50, 3072)).astype(np.float32)
    return X_train, X_test


@pytest.fixture
def preprocessor():
    return ImagePreprocessor(n_components=20, random_seed=42)


class TestFitTransform:

    def test_output_shape(self, preprocessor, sample_data):
        X_train, _ = sample_data
        result = preprocessor.fit_transform(X_train)
        assert result.shape == (200, 20)

    def test_is_fitted_after_fit_transform(self, preprocessor, sample_data):
        X_train, _ = sample_data
        assert not preprocessor.is_fitted
        preprocessor.fit_transform(X_train)
        assert preprocessor.is_fitted

    def test_variance_retained_positive(self, preprocessor, sample_data):
        X_train, _ = sample_data
        preprocessor.fit_transform(X_train)
        assert 0.0 < preprocessor.variance_retained <= 1.0


class TestTransform:

    def test_transform_shape(self, preprocessor, sample_data):
        X_train, X_test = sample_data
        preprocessor.fit_transform(X_train)
        result = preprocessor.transform(X_test)
        assert result.shape == (50, 20)

    def test_transform_before_fit_raises(self, preprocessor, sample_data):
        _, X_test = sample_data
        with pytest.raises(RuntimeError, match="not been fitted"):
            preprocessor.transform(X_test)

    def test_deterministic_output(self, sample_data):
        X_train, X_test = sample_data
        p1 = ImagePreprocessor(n_components=20, random_seed=42)
        p2 = ImagePreprocessor(n_components=20, random_seed=42)

        r1 = p1.fit_transform(X_train)
        r2 = p2.fit_transform(X_train)

        np.testing.assert_array_almost_equal(r1, r2)


class TestNormalization:

    def test_normalize_range(self, preprocessor):
        X = np.array([[0, 128, 255]], dtype=np.float32)
        result = preprocessor._normalize(X)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_normalize_zeros(self, preprocessor):
        X = np.zeros((5, 10), dtype=np.float32)
        result = preprocessor._normalize(X)
        np.testing.assert_array_equal(result, np.zeros((5, 10)))


class TestPCASummary:

    def test_summary_before_fit(self, preprocessor):
        summary = preprocessor.get_pca_summary()
        assert "error" in summary

    def test_summary_after_fit(self, preprocessor, sample_data):
        X_train, _ = sample_data
        preprocessor.fit_transform(X_train)
        summary = preprocessor.get_pca_summary()
        assert summary["n_components"] == 20
        assert 0.0 < summary["variance_retained"] <= 1.0
        assert len(summary["top_10_variance"]) == 10
