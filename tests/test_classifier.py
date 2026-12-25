from types import SimpleNamespace

import numpy as np
import pytest

from complaints_copilot.classifier import (
    Classifier,
    apply_temperature,
    fit_temperature,
    measure,
)

CLASSES = np.array(["a", "b"])


class FakeModel:
    def __init__(self, proba, classes=CLASSES):
        self.proba, self.classes_ = np.array(proba), classes

    def predict_proba(self, x):
        return np.tile(self.proba, (len(x), 1))


def calibrated_sample(n=4000):
    """Etiquetas sorteadas con las propias probabilidades: calibradas por construcción."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, n)
    return np.where(rng.uniform(size=n) < p, "a", "b"), np.column_stack([p, 1 - p])


def test_temperature_changes_confidence_but_not_the_class():
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.5, 0.4]])
    sharper = apply_temperature(proba, 0.5)
    assert sharper.sum(axis=1) == pytest.approx(1)
    assert (sharper.argmax(axis=1) == proba.argmax(axis=1)).all()
    assert (sharper.max(axis=1) > proba.max(axis=1)).all()
    assert apply_temperature(proba, 1) == pytest.approx(proba)


def test_temperature_accepts_zero_probabilities():
    assert np.isfinite(apply_temperature([[1.0, 0.0]], 0.5)).all()


def test_fit_undoes_a_known_distortion():
    y, proba = calibrated_sample()
    # Aplanar con temperatura 2 se corrige con temperatura 0,5.
    assert fit_temperature(y, apply_temperature(proba, 2), CLASSES) == pytest.approx(0.5, abs=0.05)


def test_measure_never_calibrates_with_the_evaluated_rows():
    y, proba = calibrated_sample()
    fit_rows = np.arange(len(y)) < 2000
    models = {"tfidf": proba, "average": proba}
    before = measure(y, models, fit_rows, CLASSES)
    flipped = np.where(fit_rows, y, np.where(y == "a", "b", "a"))
    after = measure(flipped, models, fit_rows, CLASSES)
    assert before["temperatures"] == after["temperatures"]
    assert before["results"]["average"]["n"] == 2000


def test_classifier_averages_calibrates_and_survives_saving(tmp_path):
    model = Classifier(FakeModel([0.9, 0.1]), FakeModel([0.5, 0.5]), temperature=0.5)
    expected = apply_temperature([[0.7, 0.3]], 0.5)
    assert model.predict_proba(["x"], np.zeros((1, 2))) == pytest.approx(expected)
    model.save(tmp_path / "model.joblib")
    loaded = Classifier.load(tmp_path / "model.joblib")
    assert loaded.predict_proba(["x"], np.zeros((1, 2))) == pytest.approx(expected)


def test_classifier_rejects_models_with_different_classes():
    with pytest.raises(ValueError, match="mismas clases"):
        Classifier(SimpleNamespace(classes_=CLASSES), SimpleNamespace(classes_=CLASSES[::-1]))
