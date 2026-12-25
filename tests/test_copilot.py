import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from complaints_copilot import coverage
from complaints_copilot.copilot import MODEL, REVIEW_REASON, Copilot, decide
from complaints_copilot.search import Index

FRAGMENTS = pl.DataFrame({
    "id": ["a", "b"],
    "law": ["Reg E", "FDCPA"],
    "section": ["12 CFR 1005.11", "15 USC 1692g"],
    "title": ["Procedures for resolving errors", "Validation of debts"],
    "citation": ["12 CFR 1005.11(c)", "15 USC 1692g(b)"],
    "url": ["https://a", "https://b"],
    "text": ["The institution shall investigate promptly.", "The collector shall cease."],
})


def reply(*quotes, applicable=True, text="You can dispute it [1]. Ask for records [1][2]."):
    return {"applicable": applicable, "answer": text,
            "citations": [{"source": s, "quote": q} for s, q in quotes]}


def test_ready_only_when_every_quote_is_literal_and_no_warning():
    result = decide(reply((1, "shall investigate promptly")), FRAGMENTS, 0.0)
    assert result["status"] == "lista"
    assert result["reply"] == "You can dispute it. Ask for records."
    assert result["citations"] == [{"citation": "12 CFR 1005.11(c)", "url": "https://a",
                                    "quote": "shall investigate promptly"}]


def test_draft_is_marked_for_review_when_something_is_doubtful():
    dropped = decide(reply((1, "shall investigate"), (2, "shall never call")), FRAGMENTS, 0.0)
    assert dropped["status"] == "revisar"
    assert len(dropped["citations"]) == len(dropped["reasons"]) == 1
    warned = decide(reply((1, "shall investigate")), FRAGMENTS, coverage.THRESHOLD + 0.01)
    assert warned["status"] == "revisar"


@pytest.mark.parametrize("answer", [
    None,
    reply(applicable=False),
    reply(),
    reply((1, "shall pay double")),
    reply((1, "shall ... promptly")),  # recortada: tampoco es literal
])
def test_escalates_without_showing_a_draft(answer):
    result = decide(answer, FRAGMENTS, 0.0)
    assert result["status"] == "escalar"
    assert "reply" not in result and result["reasons"]


def make_copilot(create):
    classes = np.array(["Credit card", "Debt collection"])
    return Copilot(
        encoder=lambda texts: np.array([[1.0, 0.0]] * len(texts)),
        classifier=SimpleNamespace(
            classes=classes, predict_proba=lambda texts, vectors: np.array([[0.2, 0.8]])
        ),
        index=Index(FRAGMENTS, np.array([[0.9, 0.1], [0.8, 0.2]])),
        detector=SimpleNamespace(
            classes_=np.array([False, True]), predict_proba=lambda x: np.array([[0.9, 0.1]])
        ),
        client=SimpleNamespace(responses=SimpleNamespace(create=create)),
    )


def test_respond_joins_every_step():
    requests = []

    def create(**request):
        requests.append(request)
        if "<rules>" in request["input"]:
            return SimpleNamespace(output_text='{"verdict": "resolves"}')
        # La cita va con el número de fuente que recibió el modelo.
        number = 1 if request["input"].index("1692g") < request["input"].index("1005.11") else 2
        return SimpleNamespace(output_text=json.dumps(reply((number, "shall cease"))))

    result = make_copilot(create).respond("A collector keeps calling")
    assert (result.status, result.product) == ("lista", "Debt collection")
    assert result.citations[0]["citation"] == "15 USC 1692g(b)"
    assert requests[0]["model"] == MODEL
    # El revisor solo recibe la norma citada.
    assert "shall cease" in requests[1]["input"] and "promptly" not in requests[1]["input"]


@pytest.mark.parametrize("verdict", ['{"verdict": "doubtful"}', '{"verdict": "does_not_resolve"}',
                                     '{"verd', "[]"])
def test_reviewer_can_only_downgrade_ready_drafts(verdict):
    def create(**request):
        if "<rules>" in request["input"]:
            return SimpleNamespace(output_text=verdict)
        number = 1 if request["input"].index("1692g") < request["input"].index("1005.11") else 2
        return SimpleNamespace(output_text=json.dumps(reply((number, "shall cease"))))

    result = make_copilot(create).respond("A collector keeps calling")
    assert (result.status, result.reasons) == ("revisar", [REVIEW_REASON])
    assert result.reply and result.citations


def test_drafts_already_marked_are_not_reviewed():
    calls = []

    def create(**request):
        calls.append(request)
        return SimpleNamespace(output_text=json.dumps(
            reply((1, "shall"), (2, "shall"), (2, "never said"))))

    assert make_copilot(create).respond("text").status == "revisar"
    assert len(calls) == 1


def bad_request(code):
    from httpx2 import Request, Response  # la librería HTTP que usa el SDK de OpenAI
    from openai import BadRequestError

    response = Response(400, request=Request("POST", "https://example.com"))
    return BadRequestError("no", response=response, body={"code": code})


def test_blocked_content_escalates_but_other_errors_are_raised():
    def failing(code):
        def create(**request):
            raise bad_request(code)
        return create

    assert make_copilot(failing("content_filter")).respond("text").status == "escalar"
    with pytest.raises(Exception, match="no"):
        make_copilot(failing("invalid_request")).respond("text")


def test_empty_complaint_is_rejected_before_calling_the_model():
    with pytest.raises(ValueError, match="vacía"):
        make_copilot(None).respond("  ")
