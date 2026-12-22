"""HTTP API: POST /ask returns a cited answer or an explicit abstention."""

from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.generate import Answer, Assistant, build_assistant
from app.ratelimit import RateLimiter

STATIC = Path(__file__).parent / "static"

state: dict[str, Assistant] = {}
limiter = RateLimiter(settings.demo_per_minute, settings.demo_per_day,
                      settings.demo_global_per_day)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["assistant"] = build_assistant(settings)
    yield
    state.clear()


app = FastAPI(title="MyInvois Assistant", lifespan=lifespan)


def role_for(x_api_key: str = Header()) -> str:
    roles = {settings.client_api_key: "client", settings.staff_api_key: "staff"}
    if x_api_key not in roles:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return roles[x_api_key]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class DemoAskRequest(AskRequest):
    role: Literal["client", "staff"] = "client"


class CitationOut(BaseModel):
    n: int
    chunk_id: str
    evidence_id: str
    title: str
    page: int
    snippet: str


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    citations: list[CitationOut]
    retrieval_ms: float
    generation_ms: float


def to_response(answer: Answer) -> AskResponse:
    return AskResponse(
        answer=answer.text,
        abstained=answer.abstained,
        citations=[CitationOut(**asdict(c)) for c in answer.citations],
        retrieval_ms=round(answer.retrieval_ms, 1),
        generation_ms=round(answer.generation_ms, 1),
    )


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "retriever": settings.retriever, "model": settings.llm_model,
            "demo_mode": settings.demo_mode}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, role: str = Depends(role_for)) -> AskResponse:
    return to_response(state["assistant"].ask(body.question, role))


def client_ip(request: Request) -> str:
    # The last X-Forwarded-For entry is the one appended by the hosting proxy; earlier
    # entries are caller-supplied and spoofable. The global daily cap is the backstop.
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[-1].strip() or (request.client.host if request.client else "?")


@app.post("/demo/ask", response_model=AskResponse, include_in_schema=False)
def demo_ask(body: DemoAskRequest, request: Request) -> AskResponse:
    """Public demo only: the visitor picks a role. Real clients use /ask with an API key."""
    if not settings.demo_mode:
        raise HTTPException(status_code=404, detail="Demo mode is off")
    refused = limiter.check(client_ip(request))
    if refused:
        raise HTTPException(status_code=429, detail=refused)
    return to_response(state["assistant"].ask(body.question, body.role))
