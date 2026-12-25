"""Compara los LLM desplegados en Azure redactando respuestas a las mismas reclamaciones.

- Usa 30 casos de desarrollo de la muestra al azar: 20 con norma aplicable y 10 sin ella. La reserva
  no se toca.
- Todos los modelos reciben la misma petición, con los artículos que encuentra el buscador.
- Las comprobaciones son automáticas: citas literales, artículo correcto y escalado cuando no hay
  norma. No miden si la explicación es jurídicamente correcta.

Sin `--run` solo estima el coste. Con `--run` llama a los modelos, y se niega a empezar si el coste
máximo posible supera el tope:

    uv run python -m complaints_copilot.compare_llms
    uv run --env-file .env python -m complaints_copilot.compare_llms --run
"""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from complaints_copilot import answer, embeddings
from complaints_copilot.classifier import Classifier
from complaints_copilot.data import PROCESSED
from complaints_copilot.evaluate_search import CASES_PATH
from complaints_copilot.search import Index, law_probabilities

REPORT_PATH = Path("reports/llms.json")
ANSWERS_DIR = Path("data/processed/llm_answers")
# Euros por millón de tokens (entrada, salida) en Azure, estándar global, a 25 de diciembre de 2026.
PRICES = {
    "gpt-5-mini": (0.2279, 1.8231),
    "gpt-5.4-mini": (0.6837, 4.1019),
    "gpt-5.4": (2.2788, 13.6730),
}
MAX_SPEND = 5.0  # euros
WITH_LAW, WITHOUT_LAW = 20, 10
# Azure reserva por minuto la entrada más la salida máxima: unos 10.000 tokens por llamada.
WORKERS = {"gpt-5-mini": 2, "gpt-5.4-mini": 2, "gpt-5.4": 1}


def choose_cases(cases: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    pool = cases.filter((pl.col("split") == "desarrollo") & (pl.col("sample") == "al azar"))
    has_law = pl.col("core").list.len() > 0
    return pl.concat([
        pool.filter(has_law).sample(WITH_LAW, seed=seed, shuffle=True),
        pool.filter(~has_law).sample(WITHOUT_LAW, seed=seed, shuffle=True),
    ])


def find_sources(cases: pl.DataFrame) -> list[pl.DataFrame]:
    encoder = embeddings.load_encoder()
    index, classifier = Index.load(encoder), Classifier.load()
    texts = cases["text"].to_list()
    vectors = encoder(texts)
    return [
        index.search(text, vector, answer.SECTIONS, laws=law_probabilities(p, classifier.classes),
                     per_section=answer.FRAGMENTS_PER_SECTION)
        for text, vector, p in zip(
            texts, vectors, classifier.predict_proba(texts, vectors), strict=True
        )
    ]


def cost(model: str, input_tokens: float, output_tokens: float) -> float:
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1e6


def estimate(requests: list[dict]) -> dict[str, float]:
    """Coste probable y máximo, en euros, sin llamar a nadie."""
    likely = highest = 0.0
    for r in requests:
        characters = len(r["instructions"]) + len(r["input"]) + len(json.dumps(r["text"]))
        likely += cost(r["model"], characters / 4, 1_000)
        highest += cost(r["model"], characters / 3, r["max_output_tokens"])
    return {"likely": likely, "highest": highest}


def call(client, request: dict, path: Path) -> dict:
    """Llama al modelo, o recupera la respuesta guardada si la petición es idéntica."""
    if path.exists():
        return json.loads(path.read_text())
    start = time.perf_counter()
    response = client.responses.create(**request)
    result = {
        "output_text": response.output_text,
        "status": response.status,
        "seconds": time.perf_counter() - start,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False))
    return result


def answer_path(request: dict) -> Path:
    digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:16]
    return ANSWERS_DIR / request["model"] / f"{digest}.json"


def score(case: dict, sources: pl.DataFrame, output_text: str) -> dict:
    reply = answer.parse(output_text)
    core = set(case["core"])
    result = {"has_law": bool(core), "valid": reply is not None,
              "found": bool(core & set(sources["section"]))}
    if reply is None:
        return result | {"applicable": None, "quotes": 0, "literal": 0, "shortened": 0,
                         "core": False, "accepted": 0}
    citations = answer.check(reply, sources)
    accepted = core | set(case["related"])
    return result | {
        "applicable": reply["applicable"],
        "quotes": len(citations),
        "literal": sum(c["literal"] for c in citations),
        "shortened": sum(c["shortened"] for c in citations),
        "core": reply["applicable"] and any(c["section"] in core for c in citations),
        "accepted": sum(c["section"] in accepted for c in citations),
    }


def summarize(rows: list[dict]) -> dict:
    with_law = [r for r in rows if r["has_law"]]
    without_law = [r for r in rows if not r["has_law"]]
    found = [r for r in with_law if r["found"]]
    quotes = sum(r["quotes"] for r in rows)
    return {
        "n": len(rows),
        "invalid": sum(not r["valid"] for r in rows),
        "quotes": quotes,
        "literal_quotes": sum(r["literal"] for r in rows) / max(quotes, 1),
        # Copian el texto pero omiten partes con puntos suspensivos, pese a pedirles que no.
        "shortened_quotes": sum(r["shortened"] for r in rows) / max(quotes, 1),
        "replies_with_altered_quote": sum(
            r["literal"] + r["shortened"] < r["quotes"] for r in rows
        ),
        # Solo cuentan los casos en los que el buscador le dio algún artículo necesario.
        "cites_needed_section": [sum(r["core"] for r in found), len(found)],
        "escalates_with_law": [sum(r["applicable"] is False for r in with_law), len(with_law)],
        "escalates_without_law": [
            sum(r["applicable"] is False for r in without_law), len(without_law)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="llama a los modelos; gasta crédito")
    run = parser.parse_args().run

    texts = pl.read_parquet(PROCESSED).select("id", "text")
    cases = choose_cases(pl.read_ndjson(CASES_PATH)).join(
        texts, on="id", how="left", maintain_order="left"
    )
    sources = find_sources(cases)
    requests = {
        model: [answer.request(model, text, found)
                for text, found in zip(cases["text"], sources, strict=True)]
        for model in PRICES
    }
    pending = [r for rs in requests.values() for r in rs if not answer_path(r).exists()]
    for model, model_requests in requests.items():
        euros = estimate(model_requests)
        print(f"{model:13} probable {euros['likely']:.2f} € | máximo {euros['highest']:.2f} €")
    total = estimate(pending)
    print(f"Pendientes: {len(pending)} llamadas, probable {total['likely']:.2f} €, "
          f"máximo {total['highest']:.2f} € (tope {MAX_SPEND:.2f} €)")
    if not run:
        return
    if total["highest"] > MAX_SPEND:
        raise SystemExit("El coste máximo supera el tope: no se llama a ningún modelo")

    client = answer.make_client()
    # Una llamada por modelo antes que el resto: un error de formato se detecta casi gratis.
    for model_requests in requests.values():
        call(client, model_requests[0], answer_path(model_requests[0]))
    pools = {model: ThreadPoolExecutor(WORKERS[model]) for model in requests}
    jobs = [pools[r["model"]].submit(call, client, r, answer_path(r))
            for model_requests in requests.values() for r in model_requests]
    for job in jobs:
        job.result()

    report = {"effort": answer.EFFORT, "cases": cases["id"].to_list(), "models": {}}
    for model, model_requests in requests.items():
        results = [call(client, r, answer_path(r)) for r in model_requests]
        rows = [score(case, found, result["output_text"]) for case, found, result
                in zip(cases.iter_rows(named=True), sources, results, strict=True)]
        spent = sum(cost(model, r["input_tokens"], r["output_tokens"]) for r in results)
        report["models"][model] = summarize(rows) | {
            "euros": spent,
            "euros_per_1000": 1000 * spent / len(results),
            "median_seconds": float(np.median([r["seconds"] for r in results])),
        }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["models"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
