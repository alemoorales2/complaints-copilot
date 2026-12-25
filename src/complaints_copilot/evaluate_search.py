"""Mide si el buscador encuentra los artículos aplicables y si avisa cuando no hay ninguno.

- Los casos están en `eval/search_cases.jsonl`: `core` son los artículos necesarios y `related`,
  otros aceptables, que no puntúan.
- `core` está vacío si ninguna de las cinco normas da una regla que resuelva la queja, aunque trate
  del tema: contratos, leyes estatales u otras normas, como Reg CC o Reg DD.
- Las etiquetas las puso Claude leyendo solo la reclamación, sin ver resultados del buscador ni del
  detector. No las ha revisado nadie.
- `split` separa los casos usados para elegir los métodos de la reserva, que es una muestra al azar.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from complaints_copilot import coverage, embeddings
from complaints_copilot.classifier import Classifier
from complaints_copilot.data import PROCESSED
from complaints_copilot.search import METHODS, Index, law_probabilities

CASES_PATH = Path("eval/search_cases.jsonl")
REPORT_PATH = Path("reports/search.json")
SPLITS = ("desarrollo", "reserva")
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


def detector_scores(without_law: np.ndarray, proba: np.ndarray, n_boot: int = 2000) -> dict:
    """Calidad del aviso de que no hay norma, con intervalos del 95 % remuestreando casos."""
    def scores(i: np.ndarray) -> dict[str, float]:
        truth, warned = without_law[i], proba[i] > coverage.THRESHOLD
        return {
            "auc": roc_auc_score(truth, proba[i]),
            "detected": warned[truth].mean(),
            "false_alarms": warned[~truth].mean(),
            "accuracy": (warned == truth).mean(),
        }

    rng = np.random.default_rng(0)
    samples = (rng.integers(0, len(proba), len(proba)) for _ in range(n_boot))
    drawn = [scores(i) for i in samples if 0 < without_law[i].sum() < len(i)]
    result = {"n": len(proba), "without_law": int(without_law.sum())}
    for name, value in scores(np.arange(len(proba))).items():
        low, high = np.quantile([d[name] for d in drawn], [0.025, 0.975])
        result[name] = {"value": float(value), "ci95": [float(low), float(high)]}
    return result


def main() -> None:
    texts = pl.read_parquet(PROCESSED).select("id", "text")
    cases = (
        pl.read_ndjson(CASES_PATH)
        .join(texts, on="id", how="left", maintain_order="left")
    )
    if cases["text"].null_count():
        raise ValueError("Hay casos cuyo texto no está en los datos")
    encoder = embeddings.load_encoder()
    index, classifier = Index.load(encoder), Classifier.load()
    vectors = encoder(cases["text"].to_list())
    proba = classifier.predict_proba(cases["text"].to_list(), vectors)

    scored: dict[str, dict[str, list]] = {split: {} for split in SPLITS}
    for case, vector, p in zip(cases.iter_rows(named=True), vectors, proba, strict=True):
        if not case["core"]:
            continue
        half = scored[case["split"]]
        variants = {m: (m, None) for m in METHODS}
        variants["hybrid_laws"] = ("hybrid", law_probabilities(p, classifier.classes))
        for name, (method, laws) in variants.items():
            found = index.search(case["text"], vector, MAX_K, method, laws)["section"].to_list()
            half.setdefault(name, []).append(case_scores(case["core"], found))
    without_law = (cases["core"].list.len() == 0).to_numpy()
    detected = coverage.without_law_probability(joblib.load(coverage.MODEL_PATH), vectors)
    rows_of = {split: (cases["split"] == split).to_numpy() for split in SPLITS}
    report = {
        "cases": cases.height,
        "without_applicable_law": int(without_law.sum()),
        "labels": "Claude, sin revisar por una persona",
        **{half: {"n": len(rows["hybrid"]), **{k: summarize(v) for k, v in rows.items()}}
           for half, rows in scored.items()},
        "detector": {
            split: detector_scores(without_law[rows], detected[rows])
            for split, rows in rows_of.items()
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for half in scored:
        print(f"{half} ({report[half]['n']} casos)")
        for name in scored[half]:
            cells = (f"{m} {v['value']:.2f} [{v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}]"
                     for m, v in report[half][name].items())
            print(f"  {name:12}", *cells)
        found = report["detector"][half]
        print(f"  aviso ({found['without_law']} de {found['n']} sin norma)",
              *(f"{m} {v['value']:.2f} [{v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}]"
                for m, v in found.items() if isinstance(v, dict)))


if __name__ == "__main__":
    main()
