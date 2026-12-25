"""Métricas de evaluación, con su incertidumbre."""

import numpy as np
from sklearn.metrics import f1_score


def bootstrap_ci(y_true, y_pred, metric, n_boot: int = 300, seed: int = 0) -> tuple[float, float]:
    """Intervalo del 95 % remuestreando reclamaciones."""
    rng = np.random.default_rng(seed)
    # Con enteros en vez de textos, cada remuestreo es mucho más rápido.
    _, codes = np.unique(np.concatenate([y_true, y_pred]), return_inverse=True)
    y_true, y_pred = codes[: len(y_true)], codes[len(y_true) :]
    samples = (rng.integers(0, len(y_true), len(y_true)) for _ in range(n_boot))
    low, high = np.quantile([metric(y_true[i], y_pred[i]) for i in samples], [0.025, 0.975])
    return float(low), float(high)


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def expected_calibration_error(confidence, correct, bins: int = 15) -> float:
    """Diferencia media entre la confianza declarada y el acierto real."""
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=float)
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(
        abs(confidence[index == b].mean() - correct[index == b].mean()) * np.mean(index == b)
        for b in np.unique(index)
    ))


def error_at_coverage(confidence, correct, coverage: float) -> float:
    """Error si solo se automatiza la fracción `coverage` más segura y el resto se escala."""
    order = np.argsort(-np.asarray(confidence), kind="stable")
    kept = order[: max(1, round(coverage * len(order)))]
    return float(1 - np.mean(np.asarray(correct, dtype=float)[kept]))
