import numpy as np
import pytest

from complaints_copilot import metrics


def test_calibration_error_is_zero_when_confidence_matches_accuracy():
    assert metrics.expected_calibration_error([0.75] * 4, [1, 1, 1, 0]) == pytest.approx(0)


def test_calibration_error_detects_overconfidence():
    assert metrics.expected_calibration_error([1.0] * 4, [1, 1, 0, 0]) == pytest.approx(0.5)


def test_error_at_coverage_keeps_the_most_confident():
    confidence, correct = [0.2, 0.9, 0.8, 0.3], [0, 1, 1, 0]
    assert metrics.error_at_coverage(confidence, correct, 0.5) == 0
    assert metrics.error_at_coverage(confidence, correct, 1.0) == 0.5


def test_bootstrap_interval_contains_the_estimate():
    y_true = np.array([0, 1] * 100)
    y_pred = np.where(np.arange(200) < 160, y_true, 1 - y_true)
    low, high = metrics.bootstrap_ci(y_true, y_pred, metrics.accuracy)
    assert low < 0.8 < high
