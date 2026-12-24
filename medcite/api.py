"""HTTP API and the built web page."""

import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .answer import Pipeline, build_pipeline
from .corpus import SOURCE_NAMES

log = logging.getLogger("uvicorn.error")
WEB_DIR = Path(__file__).parent.parent / "web" / "dist"


class AskRequest(BaseModel):
    question: str = Field(max_length=3000)  # room for a full letter

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) < 3:
            raise ValueError("question is too short")
        return value


class PassageOut(BaseModel):
    number: int
    title: str
    heading: str
    text: str
    source: str
    url: str
    similarity: float


class SentenceOut(BaseModel):
    text: str
    citations: list[int]
    support: float
    recited: bool


class RemovedOut(SentenceOut):
    problem: str


class AskResponse(BaseModel):
    question: str
    status: Literal["answered", "refused", "llm_unavailable"]
    text: str
    sentences: list[SentenceOut]
    removed: list[RemovedOut]
    passages: list[PassageOut]
    reason: str | None
    notice: str | None
    searched_for: str | None
    related: PassageOut | None  # after a refusal, what the pages say about the condition
    timings_ms: dict[str, int]


def passage_out(number: int, p) -> PassageOut:
    fields = asdict(p) | {"number": number, "source": SOURCE_NAMES.get(p.source, p.source)}
    return PassageOut(**{k: fields[k] for k in PassageOut.model_fields})


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Uvicorn's own access log prints full URLs, and /api/search has the question in its URL.
        logging.getLogger("uvicorn.access").disabled = True
        app.state.pipeline = pipeline or build_pipeline()  # load models once, at startup
        yield

    app = FastAPI(title="MedCite", version="0.5.1", lifespan=lifespan)

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - start) * 1000
        # The path only: health questions are private and must not end up in logs.
        log.info("%s %s %d %.0fms", request.method, request.url.path, response.status_code, ms)
        return response

    # Plain `def` handlers run in FastAPI's thread pool, so a slow LLM call does not block others.
    @app.post("/api/ask")
    def ask(body: AskRequest, request: Request) -> AskResponse:
        answer = request.app.state.pipeline.ask(body.question)
        fields = asdict(answer) | {
            "related": passage_out(0, answer.related) if answer.related else None,
            "passages": [passage_out(n, p) for n, p in enumerate(answer.passages, start=1)],
        }
        return AskResponse(**fields)

    @app.get("/api/search")
    def search(
        request: Request,
        q: str = Query(min_length=3, max_length=500),
        limit: int = Query(default=5, ge=1, le=20),
        mode: Literal["keyword", "vector", "hybrid"] = "hybrid",
    ) -> list[PassageOut]:
        found = request.app.state.pipeline.retriever.search(q, limit, mode)
        return [passage_out(n, p) for n, p in enumerate(found, start=1)]

    @app.get("/api/health")
    def health(request: Request) -> dict:
        return {"status": "ok", **request.app.state.pipeline.retriever.store.counts()}

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
