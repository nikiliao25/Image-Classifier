"""
Unit Tests — Model Evaluator
===============================
Tests the ModelEvaluator class for correct metric computation.

Run:  python -m pytest tests/test_evaluator.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import numpy as np
from model.evaluator import ModelEvaluator, EvaluationResult


@pytest.fixture
def class_names():
    return ["cat", "dog", "bird"]


@pytest.fixture
def evaluator(class_names):
    return ModelEvaluator(class_names=class_names)


class TestEvaluation:

    def test_perfect_accuracy(self, evaluator):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        result = evaluator.evaluate(y_true, y_pred)
        assert result.accuracy == 1.0

    def test_zero_accuracy(self, evaluator):
        y_true = np.array([0, 0, 0])
        y_pred = np.array([1, 1, 1])
        result = evaluator.evaluate(y_true, y_pred)
        assert result.accuracy == 0.0

    def test_partial_accuracy(self, evaluator):
        y_true = np.array([0, 1, 2, 0])
        y_pred = np.array([0, 1, 0, 0])  # 3/4 correct
        result = evaluator.evaluate(y_true, y_pred)
        assert result.accuracy == 0.75

    def test_confusion_matrix_shape(self, evaluator):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 1, 1, 0])
        result = evaluator.evaluate(y_true, y_pred)
        assert result.confusion_matrix.shape == (3, 3)

    def test_per_class_metrics_length(self, evaluator):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        result = evaluator.evaluate(y_true, y_pred)
        assert len(result.per_class_precision) == 3
        assert len(result.per_class_recall) == 3
        assert len(result.per_class_f1) == 3

    def test_report_text_not_empty(self, evaluator):
        y_true = np.array([0, 1, 2])
        y_pred = np.array([0, 1, 2])
        result = evaluator.evaluate(y_true, y_pred)
        assert len(result.report_text) > 0


class TestEvaluationResult:

    def test_summary_string(self, evaluator):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        result = evaluator.evaluate(y_true, y_pred)
        summary = result.summary()
        assert "100.00%" in summary

    def test_best_classes(self, evaluator):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])  # all perfect
        result = evaluator.evaluate(y_true, y_pred)
        best = result.best_classes(2)
        assert len(best) == 2
        assert all(f1 == 1.0 for _, f1 in best)

    def test_worst_classes(self, evaluator):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 0, 0])  # class 2 always wrong
        result = evaluator.evaluate(y_true, y_pred)
        worst = result.worst_classes(1)
        assert worst[0][0] == "bird"  # class 2
        assert worst[0][1] == 0.0
