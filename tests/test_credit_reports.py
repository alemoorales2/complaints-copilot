from datetime import date

import numpy as np
import polars as pl
import pytest

from complaints_copilot.credit_reports import (
    CREDIT_REPORTS,
    correct_prior,
    f1_difference,
    pick_extra,
    select_and_measure,
)

CLASSES = np.array([CREDIT_REPORTS, "Mortgage"])


def texts(rows):
    return pl.DataFrame(rows, schema=["id", "text"], orient="row").with_columns(
        pl.lit(date(2025, 6, 1)).alias("date")
    )


def test_extra_texts_never_repeat_a_known_template():
    known = texts([("k", "Please remove account 1234 from my report")])
    candidates = texts([("a", "please remove ACCOUNT 99 from my report!"), ("b", "Wrong balance"),
                        ("c", "Not my address")])
    assert sorted(pick_extra(candidates, known, 10)["id"]) == ["b", "c"]


def test_smaller_samples_are_contained_in_larger_ones():
    candidates = texts([(str(i), "word " + "a" * (i + 1)) for i in range(50)])
    known = texts([("k", "other")])
    large = pick_extra(candidates, known, 20)["id"].to_list()
    assert pick_extra(candidates, known, 5)["id"].to_list() == large[:5]


def test_prior_correction_recovers_the_target_frequencies():
    # Sin información en el texto, el modelo devuelve las frecuencias de entrenamiento.
    y_train, y_target = np.repeat(CLASSES, [60, 40]), np.repeat(CLASSES, [10, 90])
    corrected = correct_prior([[0.6, 0.4]], CLASSES, y_train, y_target)
    assert corrected[0] == pytest.approx([0.1, 0.9])


def test_f1_difference_is_positive_when_the_second_is_better():
    y = np.repeat(CLASSES, 100)
    worse = np.where(np.arange(200) < 50, CLASSES[1], y)
    result = f1_difference(y, worse, y, CREDIT_REPORTS, n_boot=50)
    assert result["n"] == 100
    assert result["difference"] == pytest.approx(1 - 2 / 3)
    assert result["ci95"][0] > 0


def test_selection_ignores_the_measured_rows():
    rng = np.random.default_rng(0)
    y = rng.choice(CLASSES, 400)
    choose = np.arange(400) < 200
    good = np.where((y == CLASSES[0])[:, None], [0.8, 0.2], [0.2, 0.8])
    noisy = np.where(rng.uniform(size=(400, 1)) < 0.3, good[:, ::-1], good)
    # "5000" es mejor donde se elige y peor donde se mide: debe elegirse igualmente.
    trap = np.where(choose[:, None], np.where(rng.uniform(size=(400, 1)) < 0.1, noisy, good),
                    good[:, ::-1])
    result = select_and_measure(y, {"0": noisy, "5000": trap}, choose, CLASSES)
    assert result["chosen"] == "5000"
    assert result["difference"]["accuracy"]["difference"] < 0
    assert not result["worth_it"]
