"""Metrics shared by the classification and regression notebooks."""

import numpy as np
import pandas as pd
from sklearn import metrics


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert a 2-D array of logits into row-wise probabilities."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def classification_summary(y_true: np.ndarray, probabilities: np.ndarray) -> pd.Series:
    """Return headline multi-class metrics.

    Args:
        y_true: Integer class labels, one per sample. Column ``i`` of ``probabilities``
            must hold the probability of label ``i``.
        probabilities: Array of shape ``(n_samples, n_classes)`` whose rows sum to 1.
    """
    y_true = np.asarray(y_true).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or len(probabilities) != len(y_true):
        raise ValueError(
            f"Expected probabilities of shape ({len(y_true)}, n_classes), "
            f"got {probabilities.shape}."
        )
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError("Rows must sum to 1. Apply softmax to logits first.")
    # float32 model outputs only sum to 1 approximately, which scikit-learn can reject.
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)

    y_pred = probabilities.argmax(axis=1)
    one_hot = np.eye(probabilities.shape[1])[y_true]
    macro = {"average": "macro", "zero_division": 0}
    return pd.Series(
        {
            "Accuracy": metrics.accuracy_score(y_true, y_pred),
            "Precision (macro)": metrics.precision_score(y_true, y_pred, **macro),
            "Recall (macro)": metrics.recall_score(y_true, y_pred, **macro),
            "F1 (macro)": metrics.f1_score(y_true, y_pred, **macro),
            "ROC-AUC (OvR, macro)": metrics.roc_auc_score(one_hot, probabilities, average="macro"),
            "PR-AUC (macro)": metrics.average_precision_score(
                one_hot, probabilities, average="macro"
            ),
            "MCC": metrics.matthews_corrcoef(y_true, y_pred),
        },
        name="value",
    )


def concordance_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Lin's concordance: like Pearson's r, but also penalises bias and scale shift."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    covariance = np.mean((y_true - y_true.mean()) * (y_pred - y_pred.mean()))
    denominator = y_true.var() + y_pred.var() + (y_true.mean() - y_pred.mean()) ** 2
    return float(2 * covariance / denominator)


def regression_summary(y_true: np.ndarray, y_pred: np.ndarray) -> pd.Series:
    """Return regression metrics in the units of the target."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} and {y_pred.shape}.")
    return pd.Series(
        {
            "R²": metrics.r2_score(y_true, y_pred),
            "RMSE": metrics.root_mean_squared_error(y_true, y_pred),
            "MAE": metrics.mean_absolute_error(y_true, y_pred),
            "Median absolute error": metrics.median_absolute_error(y_true, y_pred),
            "MAPE": metrics.mean_absolute_percentage_error(y_true, y_pred),
            "Maximum error": metrics.max_error(y_true, y_pred),
            "Concordance (CCC)": concordance_correlation(y_true, y_pred),
        },
        name="value",
    )
