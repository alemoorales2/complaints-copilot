from datetime import date

import numpy as np
import polars as pl
import pytest

from complaints_copilot import baseline, clean_test
from complaints_copilot.clean_test import SPLITS, evaluate, subsample


def frame(n_per_split=400, seed=0):
    rng = np.random.default_rng(seed)
    n = n_per_split * len(SPLITS)
    product = rng.choice(["a", "b"], n, p=[0.7, 0.3])
    return pl.DataFrame({
        "id": [str(i) for i in range(n)],
        "date": [date(2025, 6, 1)] * n,
        "product": product,
        "text": [f"{'loan' if p == 'a' else 'card'} word{rng.integers(5)}" for p in product],
        "split": np.repeat(SPLITS, n_per_split),
    })


def test_subsample_reaches_the_share_in_every_split_and_keeps_the_rest():
    df = frame()
    out = subsample(df, "a", 0.2)
    for split in SPLITS:
        part = out.filter(pl.col("split") == split)
        assert (part["product"] == "a").mean() == pytest.approx(0.2, abs=0.01)
    assert out.filter(pl.col("product") == "b").height == df.filter(pl.col("product") == "b").height
    assert out["id"].n_unique() == out.height
    assert out.equals(subsample(df, "a", 0.2))


def test_split_dates_leave_november_and_december_for_the_test():
    days = [date(2025, 9, 30), date(2025, 10, 1), date(2025, 11, 1), date(2025, 12, 31),
            date(2026, 1, 1)]
    out = clean_test.data.add_split(
        pl.DataFrame({"date": days}), clean_test.VAL_START, clean_test.TEST_START, clean_test.END
    )
    assert out["split"].to_list() == ["train", "val", "test", "test"]


def test_evaluate_scores_only_the_test_split(monkeypatch):
    df = frame()
    signal = (df["product"] == "a").to_numpy().astype(float)
    x = np.column_stack([signal, 1 - signal]) + np.random.default_rng(1).normal(0, 0.5, (1200, 2))
    vectors = {s: x[(df["split"] == s).to_numpy()] for s in SPLITS}
    fitted = []
    original = baseline.fit

    def spy(alpha, x_train, y_train):
        fitted.append((alpha, len(y_train)))
        return original(alpha, x_train, y_train)

    monkeypatch.setattr(baseline, "fit", spy)
    report = evaluate(df, vectors)
    assert fitted == [(clean_test.TFIDF_ALPHA, 400), (clean_test.EMBEDDINGS_ALPHA, 400)]
    assert report["measured"]["n_fit"] == 400
    assert report["measured"]["results"]["average_calibrated"]["n"] == 400
