"""Clasificador del proyecto: media calibrada de TF-IDF y embeddings."""

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar

from complaints_copilot import baseline, compare, embeddings
from complaints_copilot.data import PROCESSED

MODEL_PATH = Path("models/classifier.joblib")
REPORT_PATH = Path("reports/classifier.json")
# Para medir la calibración se ajusta con los días anteriores y se evalúa con el resto de mayo.
MEASURE_START = date(2026, 5, 16)


def apply_temperature(proba, temperature: float) -> np.ndarray:
    """Menos de 1 da más confianza y más de 1 la quita; nunca cambia la clase elegida."""
    logits = np.log(np.clip(np.asarray(proba, dtype=np.float64), 1e-15, 1)) / temperature
    scaled = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(y_true, proba, classes) -> float:
    """Temperatura que minimiza el log-loss."""
    def loss(temperature: float) -> float:
        return compare.row_log_loss(y_true, apply_temperature(proba, temperature), classes).mean()

    return float(minimize_scalar(loss, bounds=(0.2, 5), method="bounded").x)


@dataclass
class Classifier:
    tfidf: Any
    embeddings: Any
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if not np.array_equal(self.tfidf.classes_, self.embeddings.classes_):
            raise ValueError("Los dos modelos no predicen las mismas clases")

    @property
    def classes(self) -> np.ndarray:
        return self.embeddings.classes_

    def predict_proba(self, texts: list[str], vectors: np.ndarray) -> np.ndarray:
        """`vectors` son los embeddings de `texts`, en el mismo orden."""
        average = (self.tfidf.predict_proba(texts) + self.embeddings.predict_proba(vectors)) / 2
        return apply_temperature(average, self.temperature)

    def save(self, path: Path = MODEL_PATH) -> None:
        # Se guarda un diccionario porque, al ejecutar este módulo con `python -m`, la clase
        # quedaría registrada como `__main__.Classifier` y no se podría cargar desde otro sitio.
        joblib.dump(vars(self), path)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "Classifier":
        return cls(**joblib.load(path))


def measure(y_true, proba: dict[str, np.ndarray], fit_rows: np.ndarray, classes) -> dict:
    """Calibra cada modelo con `fit_rows` y lo evalúa solo con las demás reclamaciones."""
    y_fit, y_eval = y_true[fit_rows], y_true[~fit_rows]
    temperatures, evaluated = {}, {}
    for name, p in proba.items():
        temperatures[name] = fit_temperature(y_fit, p[fit_rows], classes)
        evaluated[name] = p[~fit_rows]
        evaluated[f"{name}_calibrated"] = apply_temperature(p[~fit_rows], temperatures[name])
    return {
        "n_fit": len(y_fit),
        "temperatures": temperatures,
        "results": {k: compare.summarize(y_eval, p, classes) for k, p in evaluated.items()},
        "average_vs_tfidf_calibrated": compare.paired_difference(
            y_eval, evaluated["tfidf_calibrated"], evaluated["average_calibrated"], classes
        ),
    }


def main() -> None:
    val = pl.read_parquet(PROCESSED).filter(pl.col("split") == "val")
    y, texts = val["product"].to_numpy(), val["text"].to_list()
    vectors = embeddings.load_split(val, "val")
    model = Classifier(joblib.load(baseline.MODEL_PATH), joblib.load(compare.MODEL_PATH))

    proba = {
        "tfidf": model.tfidf.predict_proba(texts),
        "average": model.predict_proba(texts, vectors),
    }
    fit_rows = (val["date"] < MEASURE_START).to_numpy()
    measured = measure(y, proba, fit_rows, model.classes)

    # La temperatura definitiva usa todo mayo; las métricas de arriba no la evalúan a ella,
    # sino al mismo procedimiento con menos datos.
    model.temperature = fit_temperature(y, proba["average"], model.classes)
    report = {
        "temperature": model.temperature,
        "measure_start": MEASURE_START.isoformat(),
        "measured": measured,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    model.save()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
