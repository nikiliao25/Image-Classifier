"""
Prediction Visualization
=========================
Displays a grid of test images with their true and predicted labels.
Correct predictions are highlighted in green, incorrect in red.
"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


# Colors
COLOR_CORRECT = "#27ae60"
COLOR_INCORRECT = "#e74c3c"


def plot_predictions(
    X_raw: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    n_samples: int = 16,
    n_cols: int = 4,
    figsize: tuple = (12, 12),
    save_path: str = None,
):
    """
    Display a grid of test images with true vs. predicted labels.

    Shows a balanced mix of correct and incorrect predictions.
    Correct predictions are shown in green, incorrect in red.

    Args:
        X_raw: Original (un-preprocessed) test images, shape (N, 3072).
        y_true: True labels, shape (N,).
        y_pred: Predicted labels, shape (N,).
        class_names: List of class name strings.
        n_samples: Total images to display.
        n_cols: Columns in the grid.
        figsize: Figure size in inches.
        save_path: If set, save the figure to this path instead of showing.
    """
    fig = plt.figure(figsize=figsize)
    fig.suptitle(
        "CIFAR-10 SVM Predictions",
        fontsize=16, fontweight="bold", y=0.98,
    )

    # Select a mix of correct and incorrect predictions
    selected = _select_mixed_samples(y_true, y_pred, n_samples)
    n_rows = (n_samples + n_cols - 1) // n_cols

    for i, idx in enumerate(selected[:n_samples]):
        ax = fig.add_subplot(n_rows, n_cols, i + 1)

        # Reshape flat vector → 32×32×3 image
        img = X_raw[idx].reshape(32, 32, 3)
        # Clip to valid range for display
        img = np.clip(img, 0, 255).astype(np.uint8)
        ax.imshow(img)
        ax.axis("off")

        true_label = class_names[y_true[idx]]
        pred_label = class_names[y_pred[idx]]
        is_correct = y_true[idx] == y_pred[idx]

        color = COLOR_CORRECT if is_correct else COLOR_INCORRECT
        symbol = "✓" if is_correct else "✗"

        ax.set_title(
            f"{symbol} {pred_label}\n(true: {true_label})",
            fontsize=9, color=color, fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Prediction grid saved to: {save_path}")
    else:
        plt.show()


def _select_mixed_samples(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """
    Select a balanced mix of correct and incorrect predictions
    for a representative display.

    Aims for ~2/3 correct + ~1/3 incorrect (if enough mistakes exist).
    """
    rng = np.random.RandomState(42)

    correct_idx = np.where(y_true == y_pred)[0]
    incorrect_idx = np.where(y_true != y_pred)[0]

    # Target 1/3 incorrect, 2/3 correct
    n_incorrect = min(n_samples // 3, len(incorrect_idx))
    n_correct = min(n_samples - n_incorrect, len(correct_idx))

    # Adjust if we don't have enough of either
    if n_correct + n_incorrect < n_samples:
        extra_needed = n_samples - n_correct - n_incorrect
        if len(correct_idx) > n_correct:
            n_correct = min(n_correct + extra_needed, len(correct_idx))
        elif len(incorrect_idx) > n_incorrect:
            n_incorrect = min(n_incorrect + extra_needed, len(incorrect_idx))

    selected = np.concatenate([
        rng.choice(correct_idx, n_correct, replace=False),
        rng.choice(incorrect_idx, n_incorrect, replace=False) if n_incorrect > 0 else np.array([], dtype=int),
    ])

    rng.shuffle(selected)
    return selected
