"""
SVM Classifier
================
Wraps scikit-learn's LinearSVC into a clean interface for
training, prediction, and model persistence.
"""

import time
import numpy as np
from sklearn.svm import LinearSVC


class SVMClassifier:
    """
    Support Vector Machine classifier for image classification.

    Uses LinearSVC (linear kernel) which is significantly faster than
    SVC with RBF kernel on high-dimensional data, while still achieving
    competitive accuracy on CIFAR-10 with PCA-reduced features.

    Attributes:
        model: The fitted LinearSVC instance.
        is_trained: Whether the model has been trained.
        training_time: Time taken to train (seconds).
        training_accuracy: Accuracy on training data.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 5000, random_seed: int = 42):
        """
        Args:
            C: Regularization parameter. Smaller = stronger regularization.
            max_iter: Maximum number of iterations for the solver.
            random_seed: Random seed for reproducibility.
        """
        self.model = LinearSVC(
            C=C,
            max_iter=max_iter,
            random_state=random_seed,
            dual="auto",
            loss="squared_hinge",
        )

        self.is_trained = False
        self.training_time = 0.0
        self.training_accuracy = 0.0

        self._C = C
        self._max_iter = max_iter

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Train the SVM classifier.

        Args:
            X_train: Training features, shape (n_samples, n_features).
            y_train: Training labels, shape (n_samples,).
        """
        print(f"\nTraining SVM classifier...")
        print(f"  C={self._C}, max_iter={self._max_iter}")
        print(f"  Samples: {X_train.shape[0]:,}, Features: {X_train.shape[1]}")

        start = time.perf_counter()
        self.model.fit(X_train, y_train)
        self.training_time = time.perf_counter() - start

        # Training accuracy
        train_pred = self.model.predict(X_train)
        self.training_accuracy = float(np.mean(train_pred == y_train))
        self.is_trained = True

        print(f"  Training completed in {self.training_time:.1f}s")
        print(f"  Training accuracy: {self.training_accuracy:.2%}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for new data.

        Args:
            X: Feature array, shape (n_samples, n_features).

        Returns:
            Predicted labels, shape (n_samples,).

        Raises:
            RuntimeError: If the model has not been trained.
        """
        if not self.is_trained:
            raise RuntimeError("Model has not been trained. Call train() first.")

        return self.model.predict(X)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Return SVM decision function values (confidence scores).

        Args:
            X: Feature array, shape (n_samples, n_features).

        Returns:
            Decision values, shape (n_samples, n_classes).
        """
        if not self.is_trained:
            raise RuntimeError("Model has not been trained. Call train() first.")

        return self.model.decision_function(X)

    def get_summary(self) -> dict:
        """Return a summary of the model configuration and training results."""
        return {
            "model_type": "LinearSVC",
            "C": self._C,
            "max_iter": self._max_iter,
            "is_trained": self.is_trained,
            "training_time_seconds": round(self.training_time, 2),
            "training_accuracy": round(self.training_accuracy, 4),
        }
