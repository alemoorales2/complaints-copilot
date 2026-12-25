"""Prueba limpia: repite el método completo en 2025, con meses que no se habían consultado.

Diseño fijado antes de ver ningún resultado:
- Se entrena con junio-septiembre, se calibra con octubre y se evalúa con noviembre-diciembre.
- No se elige nada: los `alpha`, el modelo de embeddings y la calibración son los de 2026.
- El método se confirma si la media calibrada tiene menos log-loss que TF-IDF calibrado y el
  intervalo del 95 % de la diferencia no incluye el cero.
- Los informes de crédito se submuestrean hasta su peso en 2026. En 2025 eran casi la mitad de los
  textos, porque el CFPB aún publicaba muchos más, y las cifras no serían comparables.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from complaints_copilot import baseline, data, embeddings
from complaints_copilot.classifier import measure
from complaints_copilot.download import FILES_2025, RAW_DIR, download

DATASET = Path("data/processed/clean_test.parquet")
EMBEDDINGS_DIR = Path("data/processed/embeddings/gte-modernbert-base-1024-2025")
REPORT_PATH = Path("reports/clean_test.json")
START = date(2025, 6, 1)
VAL_START = date(2025, 10, 1)
TEST_START = date(2025, 11, 1)
END = date(2026, 1, 1)
SPLITS = ("train", "val", "test")
CREDIT_REPORTS = "Credit reporting or other personal consumer reports"
TFIDF_ALPHA = 0.25
EMBEDDINGS_ALPHA = 0.1


def load_2025() -> pl.DataFrame:
    """Todos los textos de junio-diciembre de 2025, sin plantillas y sin submuestrear."""
    with ThreadPoolExecutor(len(FILES_2025)) as pool:
        raw = pl.concat(pool.map(lambda name: data.read_raw(download(name, RAW_DIR)), FILES_2025))
    clean = data.deduplicate(raw.filter(pl.col("date") >= START))
    return data.add_split(clean, VAL_START, TEST_START, END)


def subsample(df: pl.DataFrame, product: str, share: float, seed: int = 0) -> pl.DataFrame:
    """Reduce `product` al azar hasta que pese `share` en cada partición; no toca lo demás."""
    rng = np.random.default_rng(seed)
    kept = [df.filter(pl.col("product") != product)]
    for split in SPLITS:
        candidates = df.filter((pl.col("product") == product) & (pl.col("split") == split))
        others = kept[0].filter(pl.col("split") == split).height
        n = min(candidates.height, round(others * share / (1 - share)))
        kept.append(candidates[np.sort(rng.choice(candidates.height, n, replace=False))])
    return pl.concat(kept).sort("date", "id")


def prepare() -> pl.DataFrame:
    share = (pl.read_parquet(data.PROCESSED)["product"] == CREDIT_REPORTS).mean()
    df = subsample(load_2025(), CREDIT_REPORTS, share)
    df.write_parquet(DATASET)
    print(df.group_by("split").agg(
        pl.len(), (pl.col("product") == CREDIT_REPORTS).mean().alias("informes")
    ))
    return df


def encode(df: pl.DataFrame) -> None:
    encoder = embeddings.load_encoder()
    for name in SPLITS:
        part = df.filter(pl.col("split") == name)
        embeddings.encode_split(part, name, encoder, EMBEDDINGS_DIR)


def evaluate(df: pl.DataFrame, vectors: dict[str, np.ndarray]) -> dict:
    parts = {s: df.filter(pl.col("split") == s) for s in SPLITS}
    y = {s: part["product"].to_numpy() for s, part in parts.items()}
    texts = {s: part["text"].to_list() for s, part in parts.items()}

    vectorizer = baseline.make_vectorizer()
    tfidf = baseline.fit(TFIDF_ALPHA, vectorizer.fit_transform(texts["train"]), y["train"])
    embedded = baseline.fit(EMBEDDINGS_ALPHA, vectors["train"], y["train"])

    later = ("val", "test")
    p_tfidf = tfidf.predict_proba(vectorizer.transform(texts["val"] + texts["test"]))
    p_embedded = embedded.predict_proba(np.concatenate([vectors[s] for s in later]))
    fit_rows = np.arange(len(p_tfidf)) < len(y["val"])
    measured = measure(
        np.concatenate([y[s] for s in later]),
        {"tfidf": p_tfidf, "average": (p_tfidf + p_embedded) / 2},
        fit_rows,
        tfidf.classes_,
    )
    high = measured["average_vs_tfidf_calibrated"]["log_loss"]["ci95"][1]
    return {
        "sizes": {s: part.height for s, part in parts.items()},
        "converged": all(bool(m.n_iter_.max() < m.max_iter) for m in (tfidf, embedded)),
        "confirmed": high < 0,
        "measured": measured,
    }


def main() -> None:
    df = prepare()
    encode(df)
    vectors = {
        s: embeddings.load_split(df.filter(pl.col("split") == s), s, EMBEDDINGS_DIR)
        for s in SPLITS
    }
    report = evaluate(df, vectors)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
