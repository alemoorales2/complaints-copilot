import json
from types import SimpleNamespace

import polars as pl
import pytest

from complaints_copilot import answer, compare_llms

SOURCES = pl.DataFrame({
    "section": ["12 CFR 1005.11", "12 CFR 1005.6"],
    "citation": ["12 CFR 1005.11(c)(1)", "12 CFR 1005.6(b)"],
    "title": ["Procedures for resolving errors", "Liability of consumer"],
    "text": ["The institution shall investigate promptly—within 10 business\ndays.",
             "A consumer's liability shall not exceed $50."],
})
CASE = {"core": ["12 CFR 1005.11"], "related": ["12 CFR 1005.6"]}


def reply(applicable=True, citations=((1, "shall investigate promptly"),)):
    return {"applicable": applicable, "answer": "Text",
            "citations": [{"source": s, "quote": q} for s, q in citations]}


def test_request_numbers_the_sources_and_includes_the_complaint():
    request = answer.request("gpt-5.4", "They took my money", SOURCES)
    assert "[2] 12 CFR 1005.6(b) - Liability of consumer" in request["input"]
    assert "They took my money" in request["input"]


def test_check_accepts_typographic_changes_but_not_altered_or_misplaced_quotes():
    citations = [
        (1, "investigate promptly - within 10 business days"),
        (1, "within 45 business days"),  # alterada
        (2, "shall investigate promptly"),  # es de la otra fuente
        (2, "A consumer’s liability"),
        (9, "shall investigate"),  # fuente inexistente
        (1, " "),
    ]
    checked = answer.check(reply(citations=citations), SOURCES)
    assert [c["literal"] for c in checked] == [True, False, False, True, False, False]
    assert checked[4]["section"] is None


def test_shortened_quotes_are_not_confused_with_altered_ones():
    citations = [
        (1, "The institution ... within 10 business days"),
        (1, "The institution… within 10 business days."),
        (1, "within 10 business days ... The institution"),  # orden cambiado
        (1, "The institution ... within 45 business days"),  # alterada
        (1, "..."),
    ]
    checked = answer.check(reply(citations=citations), SOURCES)
    assert not any(c["literal"] for c in checked)
    assert [c["shortened"] for c in checked] == [True, True, False, False, False]


@pytest.mark.parametrize("text", ["", '{"applicable": true', "[]", '{"applicable": true}'])
def test_parse_rejects_cut_or_incomplete_output(text):
    assert answer.parse(text) is None


def test_scores_and_summary():
    good = compare_llms.score(CASE, SOURCES, json.dumps(reply()))
    altered = compare_llms.score(CASE, SOURCES, json.dumps(reply(citations=[(2, "invented")])))
    broken = compare_llms.score(CASE, SOURCES, "{")
    escalated = compare_llms.score(
        {"core": [], "related": []}, SOURCES, json.dumps(reply(False, ()))
    )
    assert good["core"] and not altered["core"]
    summary = compare_llms.summarize([good, altered, broken, escalated])
    assert summary["invalid"] == 1
    assert summary["literal_quotes"] == 0.5
    assert summary["cites_needed_section"] == [1, 3]
    assert summary["escalates_with_law"] == [0, 3]
    assert summary["escalates_without_law"] == [1, 1]


def test_estimate_bounds_the_cost():
    request = answer.request("gpt-5.4", "x" * 4000, SOURCES)
    euros = compare_llms.estimate([request])
    output = compare_llms.cost("gpt-5.4", 0, answer.MAX_OUTPUT_TOKENS)
    assert euros["likely"] < euros["highest"]
    assert euros["highest"] > output


def test_call_reuses_the_saved_answer(tmp_path):
    calls = []

    def create(**request):
        calls.append(request)
        usage = SimpleNamespace(input_tokens=10, output_tokens=5)
        return SimpleNamespace(output_text="{}", status="completed", usage=usage)

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    path = tmp_path / "m" / "a.json"
    first = compare_llms.call(client, {"model": "m"}, path)
    assert compare_llms.call(client, {"model": "m"}, path) == first
    assert len(calls) == 1
