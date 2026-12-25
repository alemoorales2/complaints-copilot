"""Compara en validación la referencia TF-IDF, los embeddings y la media de ambos."""

import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl

from complaints_copilot import baseline, embeddings, metrics
from complaints_copilot.data import PROCESSED

MODEL_PATH = Path("models/embeddings.joblib")
REPORT_PATH = Path("reports/embeddings.json")
ALPHA_GRID = [1.0, 0.3, 0.1, 0.03, 0.01]


def row_log_loss(y_true, proba, classes) -> np.ndarray:
    """Log-loss de cada reclamación; `classes` debe estar ordenado, como en scikit-learn."""
    picked = np.asarray(proba)[np.arange(len(y_true)), np.searchsorted(classes, y_true)]
    return -np.log(np.clip(picked, 1e-15, 1))


def paired_difference(y_true, proba_a, proba_b, classes, n_boot: int = 300, seed: int = 0) -> dict:
    """B menos A con su intervalo del 95 %, remuestreando las mismas reclamaciones en ambos."""
    codes = np.searchsorted(classes, y_true)
    preds = [np.argmax(p, axis=1) for p in (proba_a, proba_b)]
    losses = [row_log_loss(y_true, p, classes) for p in (proba_a, proba_b)]
    scores = {
        "log_loss": lambda i, m: losses[m][i].mean(),
        "accuracy": lambda i, m: metrics.accuracy(codes[i], preds[m][i]),
        "macro_f1": lambda i, m: metrics.macro_f1(codes[i], preds[m][i]),
    }
    rng = np.random.default_rng(seed)
    everything = np.arange(len(codes))
    samples = [rng.integers(0, len(codes), len(codes)) for _ in range(n_boot)]
    result = {}
    for name, score in scores.items():
        low, high = np.quantile([score(i, 1) - score(i, 0) for i in samples], [0.025, 0.975])
        result[name] = {
            "difference": float(score(everything, 1) - score(everything, 0)),
            "ci95": [float(low), float(high)],
        }
    return result


def summarize(y_true, proba, classes) -> dict:
    report = baseline.evaluate(y_true, classes[proba.argmax(axis=1)], proba.max(axis=1))
    return {"log_loss": float(row_log_loss(y_true, proba, classes).mean())} | report


def main() -> None:
    df = pl.read_parquet(PROCESSED)
    parts = {s: df.filter(pl.col("split") == s) for s in ("train", "val")}
    x = {s: embeddings.load_split(part, s) for s, part in parts.items()}
    y = {s: part["product"].to_numpy() for s, part in parts.items()}

    models = joblib.Parallel(n_jobs=len(ALPHA_GRID))(
        joblib.delayed(baseline.fit)(a, x["train"], y["train"]) for a in ALPHA_GRID
    )
    val_loss = [
        float(row_log_loss(y["val"], m.predict_proba(x["val"]), m.classes_).mean()) for m in models
    ]
    best = int(np.argmin(val_loss))
    model = models[best]

    reference = joblib.load(baseline.MODEL_PATH)
    if not np.array_equal(reference.classes_, model.classes_):
        raise ValueError("Los dos modelos no predicen las mismas clases")
    proba = {
        "tfidf": reference.predict_proba(parts["val"]["text"].to_list()),
        "embeddings": model.predict_proba(x["val"]),
    }
    # Media simple, sin pesos que ajustar: no hay nada que sobreajustar a validación.
    proba["average"] = (proba["tfidf"] + proba["embeddings"]) / 2
    report = {
        "encoder": {
            "model": embeddings.MODEL,
            "revision": embeddings.REVISION,
            "max_tokens": embeddings.MAX_TOKENS,
        },
        "val_log_loss_by_alpha": dict(zip(map(str, ALPHA_GRID), val_loss, strict=True)),
        "chosen_alpha": ALPHA_GRID[best],
        "converged": bool(model.n_iter_.max() < model.max_iter),
        "val": {name: summarize(y["val"], p, model.classes_) for name, p in proba.items()},
        "difference_vs_tfidf": {
            name: paired_difference(y["val"], proba["tfidf"], proba[name], model.classes_)
            for name in ("embeddings", "average")
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    joblib.dump(model, MODEL_PATH)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
