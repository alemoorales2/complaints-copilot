import numpy as np
import pytest
from sklearn.metrics import log_loss

from complaints_copilot.compare import paired_difference, row_log_loss

CLASSES = np.array(["a", "b"])
Y = np.array(["a", "b"] * 50)
GOOD = np.where((Y == "a")[:, None], [0.9, 0.1], [0.1, 0.9])
FLAT = np.full((100, 2), 0.5)


def test_row_log_loss_matches_sklearn():
    assert row_log_loss(Y, GOOD, CLASSES).mean() == pytest.approx(log_loss(Y, GOOD, labels=CLASSES))


def test_difference_is_second_minus_first():
    result = paired_difference(Y, FLAT, GOOD, CLASSES)
    assert result["log_loss"]["difference"] == pytest.approx(np.log(0.5) - np.log(0.9))
    assert result["accuracy"]["difference"] == pytest.approx(0.5)


def test_identical_models_have_no_difference():
    result = paired_difference(Y, GOOD, GOOD, CLASSES)
    assert all(r["difference"] == 0 and r["ci95"] == [0, 0] for r in result.values())
