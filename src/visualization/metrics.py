"""
Metrics Visualization
======================
Confusion matrix heatmap and PCA explained variance chart.
"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


def plot_confusion_matrix(
    confusion_mat: np.ndarray,
    class_names: list[str],
    figsize: tuple = (10, 8),
    save_path: str = None,
):
    """
    Display a normalized confusion matrix as a heatmap.

    Args:
        confusion_mat: Confusion matrix, shape (n_classes, n_classes).
        class_names: List of class name strings.
        figsize: Figure size in inches.
        save_path: If set, save instead of displaying.
    """
    # Normalize rows to percentages
    row_sums = confusion_mat.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.divide(
        confusion_mat.astype("float"),
        row_sums,
        where=row_sums != 0,
        out=np.zeros_like(confusion_mat, dtype=float),
    )

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_normalized, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    n_classes = len(class_names)
    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Confusion Matrix (Normalized)",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate cells
    thresh = cm_normalized.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(
                j, i,
                f"{cm_normalized[i, j]:.2f}",
                ha="center", va="center",
                color="white" if cm_normalized[i, j] > thresh else "black",
                fontsize=8,
            )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Confusion matrix saved to: {save_path}")
    else:
        plt.show()


def plot_pca_variance(
    explained_variance_ratio: np.ndarray,
    figsize: tuple = (10, 5),
    save_path: str = None,
):
    """
    Plot the cumulative explained variance of PCA components.

    Helps visualize how many components are needed to capture
    a given fraction of the total variance.

    Args:
        explained_variance_ratio: Array from PCA.explained_variance_ratio_.
        figsize: Figure size in inches.
        save_path: If set, save instead of displaying.
    """
    cumulative = np.cumsum(explained_variance_ratio)
    n = len(explained_variance_ratio)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Left: Individual variance per component
    ax1.bar(
        range(min(n, 30)), explained_variance_ratio[:30],
        color="#3498db", alpha=0.8, edgecolor="white",
    )
    ax1.set_xlabel("Component Index")
    ax1.set_ylabel("Explained Variance Ratio")
    ax1.set_title("Per-Component Variance (top 30)")

    # Right: Cumulative variance
    ax2.plot(range(n), cumulative, color="#e74c3c", linewidth=2)
    ax2.axhline(y=0.90, color="#95a5a6", linestyle="--", label="90% threshold")
    ax2.axhline(y=0.95, color="#636e72", linestyle="--", label="95% threshold")
    ax2.fill_between(range(n), cumulative, alpha=0.15, color="#e74c3c")
    ax2.set_xlabel("Number of Components")
    ax2.set_ylabel("Cumulative Explained Variance")
    ax2.set_title("Cumulative Variance")
    ax2.legend(loc="lower right")

    fig.suptitle("PCA Explained Variance Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  PCA variance plot saved to: {save_path}")
    else:
        plt.show()
