"""Experimento: ¿ayuda añadir al entrenamiento informes de crédito de 2025?

En 2026 el CFPB casi dejó de publicar sus textos: hay 1.440 para entrenar y esa clase va floja.

Diseño fijado antes de ver ningún resultado:
- Al entrenamiento de 2026 se le suman 0, 2.000, 5.000 o 15.000 informes de junio-octubre de 2025.
  Noviembre y diciembre se dejan fuera.
- Sumar ejemplos de una clase hace que el modelo la espere más a menudo. Por eso cada tamaño se
  prueba tal cual y corrigiendo las probabilidades a las frecuencias de 2026.
- Tamaño, corrección y temperatura se eligen por log-loss con el 1-15 de mayo, y se mide una vez
  con el 16-31.
- Merece la pena si sube el F1 de informes de crédito (intervalo del 95 % por encima de cero) y el
  log-loss global no empeora de forma significativa.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.metrics import f1_score

from complaints_copilot import baseline, compare, data, embeddings
from complaints_copilot.classifier import (
    MEASURE_START,
    Classifier,
    apply_temperature,
    fit_temperature,
)
from complaints_copilot.clean_test import (
    CREDIT_REPORTS,
    EMBEDDINGS_ALPHA,
    TFIDF_ALPHA,
    load_2025,
)

DATASET = Path("data/processed/credit_reports_2025.parquet")
EMBEDDINGS_DIR = Path("data/processed/embeddings/gte-modernbert-base-1024-credit")
REPORT_PATH = Path("reports/credit_reports.json")
SIZES = [0, 2_000, 5_000, 15_000]
MAX_ITER = 2_000  # con 300 no convergían todos los entrenamientos ampliados


def pick_extra(candidates: pl.DataFrame, known: pl.DataFrame, n: int, seed: int = 0):
    """`n` textos al azar cuya plantilla no aparece en `known`: evita copias en validación."""
    keys = known.select(data.template_key().alias("key")).unique()
    fresh = (
        candidates.with_columns(data.template_key().alias("key"))
        .join(keys, on="key", how="anti")
        .drop("key")
        .sort("id")
    )
    order = np.random.default_rng(seed).permutation(fresh.height)[:n]
    return fresh[order]


def correct_prior(proba, classes, y_train, y_target) -> np.ndarray:
    """Ajusta las probabilidades de las frecuencias de `y_train` a las de `y_target`."""
    def frequencies(y):
        return np.array([np.mean(y == c) for c in classes])

    scaled = np.asarray(proba, dtype=np.float64) * frequencies(y_target) / frequencies(y_train)
    return scaled / scaled.sum(axis=1, keepdims=True)


def f1_difference(y_true, pred_a, pred_b, label, n_boot: int = 1000, seed: int = 0) -> dict:
    """F1 de una clase, B menos A, con su intervalo del 95 %."""
    y, a, b = (np.asarray(v) == label for v in (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)

    def difference(i):
        return f1_score(y[i], b[i], zero_division=0) - f1_score(y[i], a[i], zero_division=0)

    samples = [difference(rng.integers(0, len(y), len(y))) for _ in range(n_boot)]
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "n": int(y.sum()),
        "difference": float(difference(np.arange(len(y)))),
        "ci95": [float(low), float(high)],
    }


def checked_proba(model, x):
    if model.n_iter_.max() >= model.max_iter:
        raise ValueError(f"El entrenamiento no converge en {model.max_iter} iteraciones")
    return model.predict_proba(x), model.classes_


def tfidf_proba(texts: list[str], y, val_texts: list[str]):
    vectorizer = baseline.make_vectorizer()
    model = baseline.fit(TFIDF_ALPHA, vectorizer.fit_transform(texts), y, MAX_ITER)
    return checked_proba(model, vectorizer.transform(val_texts))


def embeddings_proba(x, y, x_val):
    return checked_proba(baseline.fit(EMBEDDINGS_ALPHA, x, y, MAX_ITER), x_val)


def select_and_measure(y, candidates: dict[str, np.ndarray], choose: np.ndarray, classes) -> dict:
    """Elige con las filas `choose` y compara lo elegido con "0" en las demás."""
    temperatures = {k: fit_temperature(y[choose], p[choose], classes)
                    for k, p in candidates.items()}
    calibrated = {k: apply_temperature(p, temperatures[k]) for k, p in candidates.items()}
    losses = {k: float(compare.row_log_loss(y[choose], p[choose], classes).mean())
              for k, p in calibrated.items()}
    best = min(losses, key=losses.get)
    y_eval = y[~choose]
    current, chosen = calibrated["0"][~choose], calibrated[best][~choose]
    difference = compare.paired_difference(y_eval, current, chosen, classes)
    credit = f1_difference(
        y_eval, classes[current.argmax(axis=1)], classes[chosen.argmax(axis=1)], CREDIT_REPORTS
    )
    return {
        "selection_log_loss": losses,
        # Solo descriptivo, en las filas de elección: no interviene en la decisión.
        "selection_credit_reports_f1": {
            k: float(f1_score(y[choose] == CREDIT_REPORTS,
                              classes[p[choose].argmax(axis=1)] == CREDIT_REPORTS, zero_division=0))
            for k, p in calibrated.items()
        },
        "chosen": best,
        "temperatures": temperatures,
        "worth_it": credit["ci95"][0] > 0 and difference["log_loss"]["ci95"][0] <= 0,
        "current": compare.summarize(y_eval, current, classes),
        "chosen_result": compare.summarize(y_eval, chosen, classes),
        "difference": difference,
        "credit_reports_f1": credit,
    }


def prepare(df: pl.DataFrame) -> pl.DataFrame:
    candidates = load_2025().filter(
        (pl.col("product") == CREDIT_REPORTS) & (pl.col("split") != "test")
    )
    extra = pick_extra(candidates, df, max(SIZES))
    extra.write_parquet(DATASET)
    return extra


def encode(extra: pl.DataFrame) -> None:
    embeddings.encode_split(extra, "credit", embeddings.load_encoder(), EMBEDDINGS_DIR)


def main() -> None:
    df = pl.read_parquet(data.PROCESSED)
    train, val = (df.filter(pl.col("split") == s) for s in ("train", "val"))
    extra = prepare(df)
    encode(extra)

    x_extra = embeddings.load_split(extra, "credit", EMBEDDINGS_DIR)
    x_train, x_val = embeddings.load_split(train, "train"), embeddings.load_split(val, "val")
    texts, extra_texts = train["text"].to_list(), extra["text"].to_list()
    val_texts = val["text"].to_list()
    y_train = train["product"].to_numpy()
    y_fit = [np.concatenate([y_train, extra["product"].to_numpy()[:s]]) for s in SIZES]
    # Los entrenamientos no dependen entre sí. Sin textos extra son los modelos ya guardados.
    jobs = [
        joblib.delayed(tfidf_proba)(texts + extra_texts[:s], y, val_texts)
        for s, y in zip(SIZES[1:], y_fit[1:], strict=True)
    ] + [
        joblib.delayed(embeddings_proba)(np.concatenate([x_train, x_extra[:s]]), y, x_val)
        for s, y in zip(SIZES[1:], y_fit[1:], strict=True)
    ]
    fitted = joblib.Parallel(n_jobs=min(len(jobs), max(1, joblib.cpu_count() - 2)))(jobs)

    current = Classifier(joblib.load(baseline.MODEL_PATH), joblib.load(compare.MODEL_PATH))
    classes = current.classes
    if not all(np.array_equal(classes, c) for _, c in fitted):
        raise ValueError("Los modelos no predicen las mismas clases")
    proba = {"0": current.predict_proba(val_texts, x_val)}
    half = len(fitted) // 2
    for i, size in enumerate(SIZES[1:]):
        average = (fitted[i][0] + fitted[i + half][0]) / 2
        proba[str(size)] = average
        proba[f"{size}_corrected"] = correct_prior(average, classes, y_fit[i + 1], y_train)
    choose = (val["date"] < MEASURE_START).to_numpy()
    report = select_and_measure(val["product"].to_numpy(), proba, choose, classes)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
