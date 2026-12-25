import json
from types import SimpleNamespace

import polars as pl
import pytest
from test_copilot import bad_request

from complaints_copilot import evaluate_flow
from complaints_copilot.copilot import MODEL, REVIEW_REASON, Result
from complaints_copilot.evaluate_flow import (
    CASES_PATH,
    SavedAnswers,
    build_report,
    fetch,
    fetch_all,
    score,
    without_review,
)
from complaints_copilot.evaluate_search import CASES_PATH as SEARCH_CASES

SECTION_OF = {"12 CFR 1005.11(c)": "12 CFR 1005.11", "12 CFR 1005.2(m)": "12 CFR 1005.2",
              "15 USC 1692g(b)": "15 USC 1692g"}


def result(status, *citations, reasons=()):
    return Result(status, "Credit card", 0.9, citations=[{"citation": c} for c in citations],
                  reasons=list(reasons))


CASE = {"core": ["12 CFR 1005.11"], "related": ["12 CFR 1005.2"]}
NO_LAW = {"core": [], "related": ["12 CFR 1005.2"]}


def test_score_compares_cited_sections_with_labels():
    needed = score(CASE, result("lista", "12 CFR 1005.11(c)", "15 USC 1692g(b)"), SECTION_OF)
    assert (needed["lista"], needed["cites_needed"], needed["cites_accepted"]) == (1, 1, 1)
    related = score(CASE, result("revisar", "12 CFR 1005.2(m)"), SECTION_OF)
    assert (related["revisar"], related["cites_needed"], related["cites_accepted"]) == (1, 0, 1)
    assert score(NO_LAW, result("escalar"), SECTION_OF)["cites_needed"] == 0


def test_report_separates_groups_and_checks_goals():
    report = build_report(
        [CASE, CASE, NO_LAW, NO_LAW],
        [result("lista", "12 CFR 1005.11(c)"),
         result("revisar", "12 CFR 1005.11(c)", reasons=["Citas descartadas: 2."]),
         result("lista", "12 CFR 1005.2(m)"),
         result("escalar", reasons=["Citas descartadas: 1."])],
        SECTION_OF,
    )
    assert report["statuses"] == {"lista": 2, "revisar": 1, "escalar": 1}
    assert report["with_law"]["cites_needed"]["value"] == 1
    assert report["ready"] == {"n": 2, "cites_needed": 1, "without_law": 1}
    assert report["reasons"] == {"Citas descartadas": 2}
    # La mitad de los casos sin norma sale como lista: es el fallo grave.
    assert [g["met"] for g in report["goals"]] == [False, True, True, True]


def test_answers_are_fetched_once_and_blocked_ones_are_saved_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_flow, "answer_path", lambda request: tmp_path / request["input"])
    saved = SavedAnswers()
    assert saved.responses.create(model="m", input="x").output_text == ""
    assert saved.pending == [{"model": "m", "input": "x"}]

    calls = []

    def create(**request):
        calls.append(request)
        if request["input"] == "blocked":
            raise bad_request("content_filter")
        return SimpleNamespace(output_text="{}", status="completed",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=2))

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    for name in ("x", "x", "blocked"):
        fetch(client, {"model": "m", "input": name})
    assert len(calls) == 2
    saved = SavedAnswers()
    assert saved.responses.create(model="m", input="x").output_text == "{}"
    assert saved.responses.create(model="m", input="blocked").output_text == ""
    assert not saved.pending and [r["input_tokens"] for r in saved.results] == [10, 0]


def test_spending_stops_before_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_flow, "answer_path", lambda request: tmp_path / request["input"])
    monkeypatch.setattr(evaluate_flow, "BLOCK", 1)
    monkeypatch.setattr(evaluate_flow, "MAX_SPEND", 0.05)
    calls = []

    def create(**request):
        calls.append(request)
        return SimpleNamespace(output_text="{}", status="completed",
                               usage=SimpleNamespace(input_tokens=0, output_tokens=5_000))

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(evaluate_flow.answer, "make_client", lambda: client)
    requests = [{"model": MODEL, "instructions": "", "input": str(i), "text": {},
                 "max_output_tokens": 5_000} for i in range(5)]
    with pytest.raises(SystemExit, match="tope"):
        fetch_all(requests, 0.0)
    assert len(calls) == 2  # unos 0,02 € cada una: la tercera podría pasar de 0,05 €


def test_without_review_only_restores_what_the_reviewer_marked():
    marked = result("revisar", "12 CFR 1005.2(m)", reasons=[REVIEW_REASON])
    assert without_review(marked).status == "lista"
    other = result("revisar", reasons=["Citas descartadas: 1."])
    assert without_review(other) == other


def test_interval_is_not_empty_without_failures():
    low, high = evaluate_flow.summarize([{"lista": 0.0}] * 23)["lista"]["ci95"]
    assert low == 0 and 0.14 < high < 0.16


def test_flow_cases_are_new():
    cases = pl.read_ndjson(CASES_PATH)
    seen = {json.loads(line)["id"] for line in SEARCH_CASES.read_text().splitlines()}
    assert cases.height == cases["id"].n_unique() == 300
    assert sorted(cases["batch"].value_counts().rows()) == [(1, 60), (2, 80), (3, 160)]
    assert not seen & set(cases["id"])
