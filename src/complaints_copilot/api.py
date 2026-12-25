"""API y página de demo del copiloto.

    uv run --env-file .env uvicorn complaints_copilot.api:app

- `POST /api/complaints` con `{"text": "..."}` devuelve lo mismo que `Copilot.respond`.
- `GET /api/health` responde cuando los modelos ya están cargados.
- `GET /` es la demo.

No guarda ni registra las reclamaciones. Tampoco tiene acceso con contraseña ni límite de uso: antes
de publicarla hacen falta, porque cada petición gasta crédito.
"""

import logging
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from complaints_copilot import answer
from complaints_copilot.copilot import Copilot, Result

PAGE = Path(__file__).parent / "static" / "index.html"
MAX_CHARS = 3_000  # lo más largo con lo que se ha medido el flujo; también acota el coste
TIMEOUT = 30.0  # segundos por llamada al modelo
RETRIES = 2

logger = logging.getLogger("uvicorn.error")


class Complaint(BaseModel):
    text: str = Field(max_length=MAX_CHARS)

    @field_validator("text")
    @classmethod
    def not_blank(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("La reclamación está vacía")
        return text


def load_copilot() -> Copilot:
    # Quien espera delante de la página necesita un error pronto, no seis reintentos.
    client = answer.make_client().with_options(timeout=TIMEOUT, max_retries=RETRIES)
    copilot = Copilot.load(client)
    encoder, lock = copilot.encoder, threading.Lock()

    def one_at_a_time(texts):
        with lock:  # las peticiones llegan en hilos distintos y comparten la GPU
            return encoder(texts)

    copilot.encoder = one_at_a_time
    copilot.index.bm25  # noqa: B018 (se calcula ahora y no en la primera petición)
    return copilot


def create_app(load: Callable[[], Copilot] = load_copilot) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.copilot = load()
        yield

    app = FastAPI(title="Copiloto de reclamaciones bancarias", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(PAGE)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/complaints")
    def respond(complaint: Complaint, request: Request) -> Result:
        from openai import OpenAIError

        try:
            return request.app.state.copilot.respond(complaint.text)
        except OpenAIError as error:
            # Solo el tipo: el mensaje puede llevar datos del recurso o parte del relato.
            logger.error("Fallo al llamar al modelo: %s", type(error).__name__)
            raise HTTPException(503, "El modelo no responde. Inténtalo en un minuto.") from None

    return app


app = create_app()
