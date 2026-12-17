"""The inference API (L62): FastAPI in front of the course's models.

    uvicorn api.main:app --host 0.0.0.0 --port 8000        (from the project root, with PYTHONPATH=src)

Models load once, at startup (lifespan), never per request. Interactive docs: /docs.
"""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from ai01app import __version__
from ai01app.cnn import CLASSES
from ai01app.service import BadImage, load_services, read_image

STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["services"] = load_services()
    yield
    STATE.clear()


app = FastAPI(title="AI01 course models", version=__version__, lifespan=lifespan)


def services():
    return STATE["services"]


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
    return response


class Prediction(BaseModel):
    label: str
    index: int
    probability: float


class ClassifyResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


class CaptionScore(BaseModel):
    caption: str
    probability: float


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=4, ge=1, le=8)
    generate: bool = True
    min_score: float | None = Field(default=None, ge=0, le=1)   # None: RAG_MIN_SCORE (L66)


class Source(BaseModel):
    rank: int
    id: str
    lesson: str
    heading: str
    score: float


class AskResponse(BaseModel):
    answer: str | None
    sources: list[Source]
    citations_valid: bool | None = None
    llm_error: str | None = None
    abstained: bool = False
    usage: dict = {}


async def _image(file: UploadFile):
    try:
        return read_image(await file.read())
    except BadImage as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.get("/health")
def health():
    return {"status": "ok", **services().status()}


@app.get("/v1/classes")
def classes():
    return {"classes": list(CLASSES)}


@app.post("/v1/classify", response_model=ClassifyResponse)
async def classify(file: UploadFile = File(...), top_k: int = Form(3, ge=1, le=10), invert: bool = Form(False)):
    clf = services().classifier
    if clf is None:
        raise HTTPException(status_code=503, detail="classifier not loaded")
    img = await _image(file)
    return {"model_version": clf.version, "predictions": clf.predict(img, top_k, invert)}


@app.post("/v1/match", response_model=list[CaptionScore])
async def match(file: UploadFile = File(...), captions: list[str] = Form(...)):
    m = services().matcher
    if m is None:
        raise HTTPException(status_code=503, detail="matcher not loaded")
    captions = [c.strip() for c in captions if c.strip()]
    if not 2 <= len(captions) <= 32 or any(len(c) > 120 for c in captions):
        raise HTTPException(status_code=422, detail="give 2 to 32 captions of at most 120 characters")
    return m.match(await _image(file), captions)


@app.post("/v1/ask", response_model=AskResponse)
def ask(req: AskRequest):
    r = services().retriever
    if r is None:
        raise HTTPException(status_code=503, detail="retriever not loaded")
    from ai01app.rag import MIN_SCORE, NOT_COVERED, build_prompt, cited, generate
    hits = r.search(req.question, req.k)
    sources = [Source(rank=h.rank, id=h.id, lesson=h.lesson, heading=h.heading, score=round(h.score, 4)) for h in hits]
    if not req.generate:
        return AskResponse(answer=None, sources=sources)
    if hits[0].score < (MIN_SCORE if req.min_score is None else req.min_score):   # nothing fits: no model call
        return AskResponse(answer=NOT_COVERED, sources=sources, abstained=True)
    try:
        answer, usage, _ = generate(build_prompt(req.question, hits))
    except Exception as e:      # noqa: BLE001 - the sources are still useful without the model
        return AskResponse(answer=None, sources=sources, llm_error=type(e).__name__)
    _, ok = cited(answer, len(hits))
    return AskResponse(answer=answer, sources=sources, citations_valid=ok, usage=usage)
