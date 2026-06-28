"""
Model Evaluator
=================
Computes and formats evaluation metrics for the trained classifier:
accuracy, per-class precision/recall/F1, and confusion matrix.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from dataclasses import dataclass, field


@dataclass
class EvaluationResult:
    """Structured container for evaluation metrics."""

    accuracy: float
    y_true: np.ndarray
    y_pred: np.ndarray
    class_names: list[str]
    report_text: str
    confusion_matrix: np.ndarray
    per_class_precision: np.ndarray
    per_class_recall: np.ndarray
    per_class_f1: np.ndarray

    def summary(self) -> str:
        """Return a formatted summary string."""
        lines = [
            "=" * 55,
            f"  Overall Accuracy: {self.accuracy:.2%}",
            "=" * 55,
            "",
            "Classification Report:",
            self.report_text,
        ]
        return "\n".join(lines)

    def worst_classes(self, n: int = 3) -> list[tuple[str, float]]:
        """Return the N classes with lowest F1 scores."""
        pairs = list(zip(self.class_names, self.per_class_f1))
        pairs.sort(key=lambda x: x[1])
        return pairs[:n]

    def best_classes(self, n: int = 3) -> list[tuple[str, float]]:
        """Return the N classes with highest F1 scores."""
        pairs = list(zip(self.class_names, self.per_class_f1))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:n]


class ModelEvaluator:
    """
    Evaluates a trained classifier on test data and produces
    detailed metrics and reports.
    """

    def __init__(self, class_names: list[str]):
        """
        Args:
            class_names: List of human-readable class labels
                         (indexed to match y values).
        """
        self.class_names = class_names

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> EvaluationResult:
        """
        Compute full evaluation metrics.

        Args:
            y_true: Ground truth labels.
            y_pred: Predicted labels.

        Returns:
            EvaluationResult with all metrics.
        """
        accuracy = accuracy_score(y_true, y_pred)
        labels = list(range(len(self.class_names)))

        report = classification_report(
            y_true, y_pred,
            labels=labels,
            target_names=self.class_names,
            digits=3,
            zero_division=0,
        )

        cm = confusion_matrix(y_true, y_pred, labels=labels)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=None, zero_division=0,
        )

        result = EvaluationResult(
            accuracy=accuracy,
            y_true=y_true,
            y_pred=y_pred,
            class_names=self.class_names,
            report_text=report,
            confusion_matrix=cm,
            per_class_precision=precision,
            per_class_recall=recall,
            per_class_f1=f1,
        )

        return result

    def print_report(self, result: EvaluationResult) -> None:
        """Print a formatted evaluation report to stdout."""
        print(result.summary())

        # Highlight best and worst classes
        print("Best performing classes:")
        for name, f1 in result.best_classes(3):
            print(f"  ✓ {name:<12} F1={f1:.3f}")

        print("\nMost confused classes:")
        for name, f1 in result.worst_classes(3):
            print(f"  ✗ {name:<12} F1={f1:.3f}")
