"""Mide si el buscador encuentra los artículos que resuelven cada reclamación.

- Los casos están en `eval/search_cases.jsonl`: `core` son los artículos necesarios y `related`,
  otros aceptables, que no puntúan. Si `core` está vacío, ninguna de las cinco normas resuelve
  el caso.
- Las etiquetas las puso Claude antes de que existiera el buscador. No las ha revisado nadie.
- El método se eligió con los casos pares; los impares se reservaron para medirlo una sola vez.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl

from complaints_copilot import embeddings
from complaints_copilot.classifier import Classifier
from complaints_copilot.data import PROCESSED
from complaints_copilot.search import METHODS, Index, law_probabilities

CASES_PATH = Path("eval/search_cases.jsonl")
REPORT_PATH = Path("reports/search.json")
CUTOFFS = (1, 5, 10)
MAX_K = 20


def case_scores(core: list[str], found: list[str]) -> dict[str, float]:
    ranks = [found.index(section) + 1 for section in core if section in found]
    return {
        **{f"hit@{k}": float(any(r <= k for r in ranks)) for k in CUTOFFS},
        "recall@10": sum(r <= 10 for r in ranks) / len(core),
        "mrr": 1 / min(ranks) if ranks else 0.0,
    }


def summarize(rows: list[dict[str, float]], n_boot: int = 2000, seed: int = 0) -> dict:
    """Media de cada métrica con su intervalo del 95 %, remuestreando casos."""
    sample = np.random.default_rng(seed).integers(0, len(rows), (n_boot, len(rows)))
    result = {}
    for name in rows[0]:
        values = np.array([row[name] for row in rows])
        low, high = np.quantile(values[sample].mean(axis=1), [0.025, 0.975])
        result[name] = {"value": float(values.mean()), "ci95": [float(low), float(high)]}
    return result


def main() -> None:
    texts = pl.read_parquet(PROCESSED).select("id", "text")
    cases = (
        pl.read_ndjson(CASES_PATH).with_row_index("i")
        .join(texts, on="id", how="left", maintain_order="left")
    )
    if cases["text"].null_count():
        raise ValueError("Hay casos cuyo texto no está en los datos")
    encoder = embeddings.load_encoder()
    index, classifier = Index.load(encoder), Classifier.load()
    vectors = encoder(cases["text"].to_list())
    proba = classifier.predict_proba(cases["text"].to_list(), vectors)

    scored: dict[str, dict[str, list]] = {"desarrollo": {}, "reserva": {}}
    for case, vector, p in zip(cases.iter_rows(named=True), vectors, proba, strict=True):
        if not case["core"]:
            continue
        half = scored["reserva" if case["i"] % 2 else "desarrollo"]
        variants = {m: (m, None) for m in METHODS}
        variants["hybrid_laws"] = ("hybrid", law_probabilities(p, classifier.classes))
        for name, (method, laws) in variants.items():
            found = index.search(case["text"], vector, MAX_K, method, laws)["section"].to_list()
            half.setdefault(name, []).append(case_scores(case["core"], found))
    report = {
        "cases": cases.height,
        "without_applicable_law": int((cases["core"].list.len() == 0).sum()),
        "labels": "Claude, sin revisar por una persona",
        **{half: {"n": len(rows["hybrid"]), **{k: summarize(v) for k, v in rows.items()}}
           for half, rows in scored.items()},
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for half in scored:
        print(f"{half} ({report[half]['n']} casos)")
        for name in scored[half]:
            cells = (f"{m} {v['value']:.2f} [{v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}]"
                     for m, v in report[half][name].items())
            print(f"  {name:12}", *cells)


if __name__ == "__main__":
    main()
