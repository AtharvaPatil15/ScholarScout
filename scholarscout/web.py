"""The web chat: one page, plus a small JSON API that streams answers."""

import json
import logging
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .assistant import Assistant
from .models import ModelError

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
HEADERS = {
    # The page runs only its own script; the only thing it loads from elsewhere is its two fonts.
    "Content-Security-Policy": "default-src 'self'; style-src 'self' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",  # so an updated app is not shadowed by the browser's old copy
}


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=8000)


class Ask(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    history: list[Turn] = Field(default_factory=list, max_length=20)
    paper_id: int | None = Field(default=None, ge=1)
    live: bool = False  # search arXiv itself


def create_app(assistant: Assistant, allowed_hosts: list[str] | None = None) -> FastAPI:
    app = FastAPI(title="ScholarScout", docs_url=None, redoc_url=None, openapi_url=None)
    # Refusing other Host names stops a web page elsewhere from reaching this local server.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts or ["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def secure(request, call_next):
        response = await call_next(request)
        response.headers.update(HEADERS)
        return response

    @app.get("/api/status")
    def status() -> dict:
        return {**assistant.library.meta, "model": Path(assistant.model.chat_model).name}

    @app.get("/api/search")
    def search(q: str = Query(min_length=1, max_length=300)) -> dict:
        try:
            vector = assistant.model.embed([q], kind="query")[0]
        except ModelError as error:
            raise HTTPException(503, str(error)) from error
        return {"papers": [p.as_dict() for p in assistant.library.search(q, vector, 20)]}

    @app.post("/api/chat")
    def chat(ask: Ask) -> StreamingResponse:
        def events():
            try:
                history = [turn.model_dump() for turn in ask.history]
                for event in assistant.reply(ask.message, history, ask.paper_id, ask.live):
                    yield json.dumps(event) + "\n"
                yield json.dumps({"type": "done"}) + "\n"
            except ModelError as error:
                yield json.dumps({"type": "error", "text": str(error)}) + "\n"
            except Exception:
                logger.exception("Could not answer")
                yield json.dumps({"type": "error", "text": "Something went wrong. See the server log."}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
