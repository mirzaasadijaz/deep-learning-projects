import numpy as np
import pytest

from dl_utils.evaluation import (
    classification_summary,
    concordance_correlation,
    regression_summary,
    softmax,
)


def test_softmax_is_stable_for_large_logits():
    result = softmax(np.array([[1000.0, 1000.0], [0.0, np.log(3.0)]]))
    np.testing.assert_allclose(result, [[0.5, 0.5], [0.25, 0.75]])


def test_classification_summary_matches_hand_computed_accuracy():
    probabilities = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7], [0.6, 0.3, 0.1]])
    summary = classification_summary(np.array([0, 1, 2, 1]), probabilities)
    assert summary["Accuracy"] == pytest.approx(0.75)
    assert summary["Recall (macro)"] == pytest.approx((1 + 0.5 + 1) / 3)


def test_classification_summary_rejects_logits():
    with pytest.raises(ValueError, match="softmax"):
        classification_summary(np.array([0, 1]), np.array([[3.0, -1.0], [0.0, 2.0]]))


def test_classification_summary_rejects_length_mismatch():
    with pytest.raises(ValueError, match="shape"):
        classification_summary(np.array([0, 1, 1]), np.array([[0.5, 0.5]]))


def test_concordance_penalises_bias_that_pearson_ignores():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert concordance_correlation(y, y) == pytest.approx(1.0)
    assert np.corrcoef(y, y + 2)[0, 1] == pytest.approx(1.0)
    assert concordance_correlation(y, y + 2) < 0.5


def test_regression_summary_values_and_shape_check():
    summary = regression_summary(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]))
    assert summary["MAE"] == pytest.approx(2 / 3)
    assert summary["RMSE"] == pytest.approx(np.sqrt(4 / 3))
    # Without the check, (3,) against (3, 1) would broadcast to a wrong result.
    with pytest.raises(ValueError, match="Shape"):
        regression_summary(np.zeros(3), np.zeros((3, 1)))
