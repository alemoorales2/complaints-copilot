"""Referencia: predecir el producto con TF-IDF y regresión logística."""

import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.pipeline import make_pipeline

from complaints_copilot import metrics
from complaints_copilot.data import PROCESSED

MODEL_PATH = Path("models/baseline.joblib")
REPORT_PATH = Path("reports/baseline.json")
ALPHA_GRID = [0.5, 0.25, 0.125]  # más alto = más regularización
COVERAGES = [0.5, 0.7, 0.9, 1.0]


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=5, max_features=100_000, sublinear_tf=True, dtype=np.float32
    )


def fit(alpha: float, x_train, y_train, max_iter: int = 300) -> LogisticRegression:
    return LogisticRegression(alpha=alpha, max_iter=max_iter).fit(x_train, y_train)


def evaluate(y_true, y_pred, confidence) -> dict:
    correct = np.asarray(y_true) == np.asarray(y_pred)
    labels = sorted(set(y_true))
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": metrics.accuracy(y_true, y_pred),
        "accuracy_ci95": metrics.bootstrap_ci(y_true, y_pred, metrics.accuracy),
        "macro_f1": metrics.macro_f1(y_true, y_pred),
        "macro_f1_ci95": metrics.bootstrap_ci(y_true, y_pred, metrics.macro_f1),
        "ece": metrics.expected_calibration_error(confidence, correct),
        "error_at_coverage": {
            str(c): metrics.error_at_coverage(confidence, correct, c) for c in COVERAGES
        },
        "f1_by_product": dict(zip(labels, map(float, per_class), strict=True)),
    }


def main() -> None:
    df = pl.read_parquet(PROCESSED)
    parts = {s: df.filter(pl.col("split") == s) for s in ("train", "val", "test")}
    y = {s: part["product"].to_numpy() for s, part in parts.items()}

    vectorizer = make_vectorizer()
    x = {"train": vectorizer.fit_transform(parts["train"]["text"].to_list())}
    x |= {s: vectorizer.transform(parts[s]["text"].to_list()) for s in ("val", "test")}

    # Se elige en validación y por log-loss: la confianza decidirá qué casos se escalan,
    # así que importan las probabilidades y no solo la clase más probable.
    models = joblib.Parallel(n_jobs=len(ALPHA_GRID))(
        joblib.delayed(fit)(a, x["train"], y["train"]) for a in ALPHA_GRID
    )
    val_loss = [
        float(log_loss(y["val"], m.predict_proba(x["val"]), labels=m.classes_)) for m in models
    ]
    best = int(np.argmin(val_loss))
    model = models[best]

    proba = model.predict_proba(x["test"])
    pred = model.classes_[proba.argmax(axis=1)]
    values, counts = np.unique(y["train"], return_counts=True)
    majority = np.full(len(y["test"]), values[counts.argmax()], dtype=object)

    report = {
        "sizes": {s: part.height for s, part in parts.items()},
        "val_log_loss_by_alpha": dict(zip(map(str, ALPHA_GRID), val_loss, strict=True)),
        "chosen_alpha": ALPHA_GRID[best],
        "converged": bool(model.n_iter_.max() < model.max_iter),
        "majority_test": {
            "accuracy": metrics.accuracy(y["test"], majority),
            "macro_f1": metrics.macro_f1(y["test"], majority),
        },
        "test": evaluate(y["test"], pred, proba.max(axis=1)),
    }
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(make_pipeline(vectorizer, model), MODEL_PATH)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
