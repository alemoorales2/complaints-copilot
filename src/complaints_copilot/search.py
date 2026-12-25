"""Buscador de normativa: combina palabras (BM25) y significado (embeddings).

Uso: uv run python -m complaints_copilot.search "texto de la reclamación, en inglés"
"""

import hashlib
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from complaints_copilot import embeddings
from complaints_copilot.regulations import DATASET

EMBEDDINGS_ROOT = Path("data/processed/embeddings")
LAW_NAMES = {
    "Reg E": "Regulation E, Electronic Fund Transfers",
    "Reg X": "Regulation X, Real Estate Settlement Procedures and Mortgage Servicing",
    "Reg Z": "Regulation Z, Truth in Lending",
    "FCRA": "Fair Credit Reporting Act",
    "FDCPA": "Fair Debt Collection Practices Act",
}
# Normas propias de cada producto. Solo dan más peso: nunca descartan las demás, porque el
# clasificador falla y una reclamación puede tocar varias normas.
PRODUCT_LAWS = {
    "Checking or savings account": {"Reg E", "FCRA"},
    "Credit card": {"Reg Z", "FCRA"},
    "Credit reporting or other personal consumer reports": {"FCRA"},
    "Debt collection": {"FDCPA", "FCRA"},
    "Debt or credit management": {"FDCPA", "FCRA"},
    "Money transfer, virtual currency, or money service": {"Reg E"},
    "Mortgage": {"Reg X", "Reg Z"},
    "Payday loan, title loan, personal loan, or advance loan": {"Reg Z", "FCRA"},
    "Prepaid card": {"Reg E"},
    "Student loan": {"Reg Z", "FCRA"},
    "Vehicle loan or lease": {"Reg Z", "FCRA"},
}
METHODS = ("bm25", "embeddings", "hybrid")
RRF_K = 60  # valor habitual; suaviza la ventaja de los primeros puestos
POOL = 200  # fragmentos de cada método que entran en la combinación


class BM25:
    """BM25 clásico, con los pesos precalculados en una matriz dispersa."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.vectorizer = CountVectorizer(stop_words="english")
        counts = self.vectorizer.fit_transform(texts).tocoo()
        lengths = np.bincount(counts.row, counts.data, len(texts))
        frequency = np.bincount(counts.col, minlength=counts.shape[1])
        idf = np.log1p((len(texts) - frequency + 0.5) / (frequency + 0.5))
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        data = idf[counts.col] * counts.data * (k1 + 1) / (counts.data + norm[counts.row])
        self.weights = sparse.csc_matrix((data, (counts.row, counts.col)), shape=counts.shape)

    def scores(self, query: str) -> np.ndarray:
        present = self.vectorizer.transform([query]).indices
        return np.asarray(self.weights[:, present].sum(axis=1)).ravel()


def with_context(df: pl.DataFrame) -> pl.DataFrame:
    """Antepone la norma y el título del artículo: muchos fragmentos no dicen de qué tratan."""
    name = pl.col("law").replace_strict(LAW_NAMES)
    return df.with_columns(pl.concat_str([name, pl.lit(". "), "title", pl.lit("\n"), "text"]))


def embeddings_dir(df: pl.DataFrame) -> Path:
    """La carpeta depende del contenido: si cambian los fragmentos, se recalculan."""
    digest = hashlib.sha256("\0".join([*df["id"], *df["text"]]).encode()).hexdigest()[:12]
    return EMBEDDINGS_ROOT / f"regulations-{digest}"


def law_probabilities(proba: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    """Probabilidad de que cada norma sea propia del producto, según el clasificador."""
    return {
        law: float(sum(p for p, c in zip(proba, classes, strict=True) if law in PRODUCT_LAWS[c]))
        for law in LAW_NAMES
    }


@dataclass
class Index:
    fragments: pl.DataFrame
    vectors: np.ndarray

    @cached_property
    def bm25(self) -> BM25:
        return BM25(with_context(self.fragments)["text"].to_list())

    def scores(self, query: str, vector: np.ndarray, method: str = "hybrid") -> np.ndarray:
        """Puntuación de cada fragmento; `vector` es el embedding de `query`."""
        if method == "bm25":
            return self.bm25.scores(query)
        if method == "embeddings":
            return self.vectors @ vector
        total = np.zeros(len(self.vectors))
        for scores in (self.bm25.scores(query), self.vectors @ vector):
            best = np.argsort(-scores, kind="stable")[:POOL]
            best = best[scores[best] > 0]  # sin nada en común no se puntúa por posición
            total[best] += 1 / (RRF_K + 1 + np.arange(len(best)))
        return total

    def search(
        self,
        query: str,
        vector: np.ndarray,
        k: int = 10,
        method: str = "hybrid",
        laws: dict[str, float] | None = None,
        per_section: int = 1,
    ) -> pl.DataFrame:
        """Los `k` artículos más relevantes, con sus `per_section` mejores fragmentos.

        El orden de los artículos lo marca su mejor fragmento.
        Con `laws`, un fragmento de una norma segura (probabilidad 1) puntúa el doble.
        """
        scores = self.scores(query, vector, method)
        if laws:
            scores = scores * (1 + self.fragments["law"].replace_strict(laws).to_numpy())
        ranked = self.fragments.with_columns(pl.Series("score", scores)).sort(
            "score", descending=True, maintain_order=True
        )
        best = ranked.select(pl.col("section").unique(maintain_order=True).head(k)).with_row_index()
        return (
            ranked.join(best, on="section", maintain_order="left")
            .filter(pl.int_range(pl.len()).over("section") < per_section)
            .sort("index", maintain_order=True)
            .drop("index")
        )

    @classmethod
    def load(cls, encoder: embeddings.Encoder | None = None) -> "Index":
        """Carga el índice; la primera vez calcula los embeddings de la normativa."""
        fragments = pl.read_parquet(DATASET)
        documents = with_context(fragments)
        out_dir = embeddings_dir(documents)
        if encoder:
            embeddings.encode_split(documents, "regulations", encoder, out_dir)
        return cls(fragments, embeddings.load_split(documents, "regulations", out_dir))


def main() -> None:
    import joblib

    from complaints_copilot import coverage
    from complaints_copilot.classifier import Classifier

    text = " ".join(sys.argv[1:])
    if not text:
        raise SystemExit(__doc__)
    encoder = embeddings.load_encoder()
    index, classifier = Index.load(encoder), Classifier.load()
    vector = encoder([text])
    proba = classifier.predict_proba([text], vector)[0]
    print(f"{classifier.classes[proba.argmax()]} (confianza {proba.max():.0%})\n")
    without_law = coverage.without_law_probability(joblib.load(coverage.MODEL_PATH), vector)[0]
    if without_law > coverage.THRESHOLD:
        print(f"AVISO: quizá ninguna de las cinco normas lo resuelve ({without_law:.0%}). "
              "Conviene que lo vea una persona.\n")
    laws = law_probabilities(proba, classifier.classes)
    for row in index.search(text, vector[0], laws=laws).iter_rows(named=True):
        print(f"{row['law']} | {row['citation']} | {row['title']}\n  {row['url']}")


if __name__ == "__main__":
    main()
