"""Mide el flujo completo (`copilot.py`) con reclamaciones de mayo tomadas al azar.

- Los casos están en `eval/flow_cases.jsonl`, con el mismo criterio que `evaluate_search.py`. Las
  etiquetas las puso Claude antes de ver los resultados de cada tanda y no las ha revisado nadie.
- Las tandas 1 y 2 midieron el flujo sin revisor y después sirvieron para elegirlo (`review.py`): ya
  son de desarrollo. La que cuenta es la 3, con 160 casos nuevos.
- Se llama a `Copilot.respond`, igual que en uso real; solo se intercepta el cliente para guardar
  las respuestas y contar tokens.
- `without_review` es el mismo flujo sin el revisor, con las mismas respuestas.

Los objetivos (`GOALS`) se fijaron antes de leer los casos de la tanda 3, que se mide una sola vez.
Si se cambia algo por lo visto en ella, hacen falta casos nuevos.

Sin `--run` solo estima el coste:

    uv run python -m complaints_copilot.evaluate_flow
    uv run --env-file .env python -m complaints_copilot.evaluate_flow --run
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy.stats import binomtest

from complaints_copilot import answer
from complaints_copilot.compare_llms import WORKERS, answer_path, call, cost, estimate
from complaints_copilot.copilot import MODEL, REVIEW_REASON, Copilot, Result
from complaints_copilot.data import PROCESSED

CASES_PATH = Path("eval/flow_cases.jsonl")
REPORT_PATH = Path("reports/flow.json")
MAX_SPEND = 2.5  # euros, por ejecución
BLOCK = 40  # llamadas entre una comprobación del gasto y la siguiente
STATUSES = ("lista", "revisar", "escalar")
# (grupo, métrica, valor o extremo superior de su intervalo, sentido, límite)
GOALS = [
    # El fallo grave, dar por buena una norma que no hay. Se exige al intervalo, no solo a la cifra.
    ("without_law", "lista", "high", "<=", 0.10),
    ("with_law", "cites_needed", "value", ">=", 0.60),
    ("with_law", "escalar", "value", "<=", 0.25),
    # Sin esto bastaría con marcarlo todo para revisar.
    ("with_law", "lista", "value", ">=", 0.40),
]


class SavedAnswers:
    """Hace de cliente de OpenAI sin llamar a nadie: devuelve lo guardado y anota lo que falta."""

    def __init__(self) -> None:
        self.pending: list[dict] = []
        self.results: list[dict] = []

    @property
    def responses(self) -> "SavedAnswers":
        return self

    def create(self, **request) -> SimpleNamespace:
        path = answer_path(request)
        if not path.exists():
            self.pending.append(request)
            return SimpleNamespace(output_text="")
        self.results.append(json.loads(path.read_text()))
        return SimpleNamespace(output_text=self.results[-1]["output_text"])


def fetch(client, request: dict) -> None:
    """Pide una respuesta y la guarda. Un relato bloqueado se guarda vacío: lo verá una persona."""
    from openai import BadRequestError

    path = answer_path(request)
    try:
        call(client, request, path)
    except BadRequestError as error:
        if error.code != "content_filter":
            raise
        blocked = {"output_text": "", "status": "blocked", "seconds": 0.0,
                   "input_tokens": 0, "output_tokens": 0}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(blocked))


def summarize(rows: list[dict[str, float]]) -> dict:
    """Proporción de cada métrica con su intervalo exacto del 95 % (Clopper-Pearson).

    Remuestrear daría un intervalo de 0 a 0 cuando no hay ningún fallo.
    """
    result = {}
    for name in rows[0]:
        count = int(sum(row[name] for row in rows))
        interval = binomtest(count, len(rows)).proportion_ci()
        result[name] = {"count": count, "value": count / len(rows),
                        "ci95": [float(interval.low), float(interval.high)]}
    return result


def score(case: dict, result: Result, section_of: dict[str, str]) -> dict[str, float]:
    """Resultado de un caso; las citas de `result` ya son solo las literales."""
    core = set(case["core"])
    cited = {section_of[c["citation"]] for c in result.citations}
    return {
        **{status: float(result.status == status) for status in STATUSES},
        "cites_needed": float(bool(core & cited)),
        "cites_accepted": float(bool((core | set(case["related"])) & cited)),
    }


def check_goals(report: dict) -> list[dict]:
    checked = []
    for group, metric, stat, sign, limit in GOALS:
        found = report[group][metric]
        value = found["ci95"][1] if stat == "high" else found["value"]
        checked.append({
            "group": group, "metric": metric, "stat": stat, "goal": f"{sign} {limit}",
            "value": value, "met": value <= limit if sign == "<=" else value >= limit,
        })
    return checked


def without_review(result: Result) -> Result:
    """El resultado que habría dado el flujo sin el revisor, que solo actúa sobre las "lista"."""
    if REVIEW_REASON not in result.reasons:
        return result
    return replace(result, status="lista", reasons=[])


def build_report(cases: list[dict], results: list[Result], section_of: dict[str, str]) -> dict:
    scored = [
        (bool(case["core"]), result, score(case, result, section_of))
        for case, result in zip(cases, results, strict=True)
    ]
    report = {
        "n": len(cases),
        "statuses": {s: sum(r.status == s for r in results) for s in STATUSES},
    }
    for name, has_law in (("with_law", True), ("without_law", False)):
        rows = [row for law, _, row in scored if law == has_law]
        report[name] = {"n": len(rows), **summarize(rows)}
    ready = [(law, row) for law, result, row in scored if result.status == "lista"]
    # De lo que se daría por bueno sin revisar, cuánto cita un artículo necesario.
    report["ready"] = {
        "n": len(ready),
        "cites_needed": sum(row["cites_needed"] for _, row in ready),
        "without_law": sum(not law for law, _ in ready),
    }
    # Los motivos llevan cifras propias de cada caso: se agrupan sin ellas.
    report["reasons"] = dict(Counter(
        reason.split(":")[0].split(" (")[0].rstrip(".") for r in results for reason in r.reasons
    ).most_common())
    report["goals"] = check_goals(report)
    return report


def answer_all(
    copilot: Copilot, texts: list[str], run: bool
) -> tuple[list[Result], list[dict]]:
    """Responde a todo pidiendo a la vez lo que falta: primero los borradores, luego las revisiones.

    El revisor depende del borrador, así que sus peticiones solo se conocen en la segunda vuelta.
    """
    spent = 0.0
    while True:
        copilot.client = saved = SavedAnswers()
        results = [copilot.respond(text) for text in texts]
        if not saved.pending:
            return results, saved.results
        print(f"{len(saved.pending)} llamadas pendientes: probable "
              f"{estimate(saved.pending)['likely']:.2f} €", flush=True)
        if not run:
            return results, saved.results
        spent = fetch_all(saved.pending, spent)


def fetch_all(requests: list[dict], spent: float) -> float:
    """Pide todo por bloques y se para antes de que el siguiente pueda superar el tope."""
    client = answer.make_client()
    for start in range(0, len(requests), BLOCK):
        block = requests[start:start + BLOCK]
        if spent + estimate(block)["highest"] > MAX_SPEND:
            raise SystemExit(f"Gastados {spent:.2f} €: el siguiente bloque podría superar el tope")
        with ThreadPoolExecutor(WORKERS[MODEL]) as pool:
            list(pool.map(fetch, [client] * len(block), block))
        for request in block:
            saved = json.loads(answer_path(request).read_text())
            spent += cost(request["model"], saved["input_tokens"], saved["output_tokens"])
    return spent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="llama al modelo; gasta crédito")
    run = parser.parse_args().run

    texts = pl.read_parquet(PROCESSED).select("id", "text")
    cases = pl.read_ndjson(CASES_PATH).join(texts, on="id", how="left", maintain_order="left")
    if cases["text"].null_count():
        raise ValueError("Hay casos cuyo texto no está en los datos")

    copilot = Copilot.load(SavedAnswers())
    results, answers = answer_all(copilot, cases["text"].to_list(), run)
    if not run:
        return
    fragments = copilot.index.fragments
    section_of = dict(zip(fragments["citation"], fragments["section"], strict=True))
    rows = cases.drop("text").to_dicts()
    batches = {}
    for batch in sorted({row["batch"] for row in rows}):
        chosen = [(c, r) for c, r in zip(rows, results, strict=True) if c["batch"] == batch]
        labels, found = map(list, zip(*chosen, strict=True))
        batches[str(batch)] = build_report(labels, found, section_of) | {
            "without_review": build_report(labels, list(map(without_review, found)), section_of)
        }
    spent = sum(cost(MODEL, r["input_tokens"], r["output_tokens"]) for r in answers)
    report = {
        "model": MODEL,
        "labels": "Claude, sin revisar por una persona",
        "batches": batches,
        "euros": spent,
        "euros_per_1000": 1000 * spent / len(results),
        "median_model_seconds": float(np.median([r["seconds"] for r in answers])),
        "cases": [
            {"id": case["id"], "batch": case["batch"], "has_law": bool(case["core"]),
             "status": result.status, "product": result.product,
             "confidence": round(result.confidence, 3),
             "cited": sorted({section_of[c["citation"]] for c in result.citations}),
             "reasons": result.reasons}
            for case, result in zip(rows, results, strict=True)
        ],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for name, batch in batches.items():
        before = batch["without_review"]
        print(f"\nTanda {name}: {batch['n']} casos, {batch['statuses']}, listas {batch['ready']}")
        print(f"  sin revisor: {before['statuses']}, listas {before['ready']}")
        for g in batch["goals"]:
            found = batch[g["group"]]
            m = found[g["metric"]]
            print(f"  {g['group']:12} {g['metric']:13} {m['count']}/{found['n']} = "
                  f"{m['value']:.0%} [{m['ci95'][0]:.0%}-{m['ci95'][1]:.0%}] objetivo {g['goal']}: "
                  f"{'cumple' if g['met'] else 'NO cumple'}")
    print({k: report[k] for k in ("euros", "euros_per_1000", "median_model_seconds")})


if __name__ == "__main__":
    main()
