"""Plots shared by the notebooks."""

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def plot_history(
    history: Mapping[str, Sequence[float]], metrics: Sequence[str] = ("accuracy", "loss")
) -> None:
    """Plot training and validation curves from ``model.fit(...).history``."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 4), squeeze=False)
    for ax, metric in zip(axes[0], metrics, strict=True):
        epochs = range(1, len(history[metric]) + 1)
        ax.plot(epochs, history[metric], label="train")
        ax.plot(epochs, history[f"val_{metric}"], label="validation")
        ax.set(title=metric.capitalize(), xlabel="Epoch", ylabel=metric)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    plt.show()


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]
) -> None:
    """Plot a confusion matrix with one row and column per class."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=range(len(class_names)),
        display_labels=class_names,
        cmap="Blues",
        colorbar=False,
        xticks_rotation=45,
        ax=ax,
    )
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    plt.show()
