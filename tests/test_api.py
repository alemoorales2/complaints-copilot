import pytest
from fastapi.testclient import TestClient
from openai import OpenAIError

from complaints_copilot.api import MAX_CHARS, create_app
from complaints_copilot.copilot import Result

RESULT = Result("lista", "Debt collection", 0.9, reply="You can dispute it.", citations=[
    {"citation": "15 USC 1692g(b)", "url": "https://b", "quote": "shall cease"}])


class FakeCopilot:
    def __init__(self, outcome=RESULT):
        self.outcome, self.texts = outcome, []

    def respond(self, text):
        self.texts.append(text)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.fixture
def serve():
    clients = []

    def start(copilot):
        client = TestClient(create_app(lambda: copilot))
        client.__enter__()  # arranca la aplicación, que carga el copiloto
        clients.append(client)
        return client

    yield start
    for client in clients:
        client.__exit__(None, None, None)


def test_returns_the_whole_result(serve):
    copilot = FakeCopilot()
    response = serve(copilot).post("/api/complaints", json={"text": "They keep calling"})
    assert response.status_code == 200
    assert response.json() == {
        "status": "lista", "product": "Debt collection", "confidence": 0.9,
        "reply": "You can dispute it.", "citations": RESULT.citations, "reasons": [],
    }
    assert copilot.texts == ["They keep calling"]


@pytest.mark.parametrize("body", [{}, {"text": "  \n"}, {"text": "a" * (MAX_CHARS + 1)}])
def test_invalid_complaints_never_reach_the_model(serve, body):
    copilot = FakeCopilot()
    assert serve(copilot).post("/api/complaints", json=body).status_code == 422
    assert copilot.texts == []


def test_model_failure_hides_the_details(serve, caplog):
    client = serve(FakeCopilot(OpenAIError("secret-resource.azure.com")))
    response = client.post("/api/complaints", json={"text": "They keep calling"})
    assert response.status_code == 503
    assert "secret" not in response.text + caplog.text
    assert "keep calling" not in caplog.text


def test_serves_the_page_and_health(serve):
    client = serve(FakeCopilot())
    assert client.get("/api/health").json() == {"status": "ok"}
    page = client.get("/")
    assert "text/html" in page.headers["content-type"]
    # La página corta el texto donde lo rechaza la API.
    assert f'maxlength="{MAX_CHARS}"' in page.text
