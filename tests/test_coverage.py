import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LogisticRegression

from complaints_copilot.coverage import (
    WITH_LAW,
    WITHOUT_LAW,
    matches,
    weak_labels,
    without_law_probability,
)
from complaints_copilot.data import PROCESSED
from complaints_copilot.evaluate_search import detector_scores


def test_weak_labels_leave_doubtful_reasons_out():
    df = pl.DataFrame({
        "product": ["Credit card", "Credit card", "Credit card", "Debt collection", "Mortgage"],
        "issue": ["Closing your account", "Other features, terms, or problems", "Fees or interest",
                  "Communication tactics", "Incorrect information on your report"],
        "sub_issue": ["Company closed your account", "Other problem", None, None, None],
    })
    assert weak_labels(df).to_list() == [True, None, False, False, False]


def test_probability_is_that_of_having_no_law():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    model = LogisticRegression().fit(x, np.array([False, False, True, True]))
    low, high = without_law_probability(model, np.array([[-2.0], [2.0]]))
    assert low < 0.5 < high


def test_detector_scores_separate_misses_from_false_alarms():
    without_law = np.array([True, True, False, False, False, False])
    scores = detector_scores(without_law, np.array([0.9, 0.1, 0.8, 0.2, 0.0, 0.0]), n_boot=50)
    assert (scores["n"], scores["without_law"]) == (6, 2)
    assert scores["detected"]["value"] == 0.5
    assert scores["false_alarms"]["value"] == 0.25
    assert scores["accuracy"]["value"] == pytest.approx(4 / 6)


@pytest.mark.skipif(not PROCESSED.exists(), reason="faltan los datos")
def test_every_rule_matches_real_complaints_and_none_contradicts_another():
    df = pl.read_parquet(PROCESSED, columns=["product", "issue", "sub_issue"])
    assert all(df.filter(matches([rule])).height for rule in WITHOUT_LAW + WITH_LAW)
    assert df.filter(matches(WITHOUT_LAW) & matches(WITH_LAW)).is_empty()
