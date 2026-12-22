"""HTTP API: POST /ask returns a cited answer or an explicit abstention."""

from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.generate import Assistant, build_assistant

state: dict[str, Assistant] = {}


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


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "retriever": settings.retriever, "model": settings.llm_model}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, role: str = Depends(role_for)) -> AskResponse:
    answer = state["assistant"].ask(body.question, role)
    return AskResponse(
        answer=answer.text,
        abstained=answer.abstained,
        citations=[CitationOut(**asdict(c)) for c in answer.citations],
        retrieval_ms=round(answer.retrieval_ms, 1),
        generation_ms=round(answer.generation_ms, 1),
    )
