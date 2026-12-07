"""RAG checks that need no encoder download, no index and no language model (L66; CI runs them)."""
import importlib.util
import json

import pytest
from fastapi.testclient import TestClient

from ai01app import rag
from ai01app.rag import Hit, build_prompt, chunk_text, slide_chunks

SLIDES = """# L99 test
## L99-01
> heading: First idea
@ some-source
" A tensor holds numbers.
## L99-02
> heading: Recap
> SHOT terminal: ls
& We built a tensor.
Next: how do we train it?
"""


def test_slide_chunks_one_per_slide_without_cues_or_preview(tmp_path):
    p = tmp_path / "slides.md"
    p.write_text(SLIDES, encoding="utf-8")
    assert list(slide_chunks(p, "L99")) == [("L99-01", "First idea", "A tensor holds numbers."),
                                            ("L99-02", "Recap", "We built a tensor.")]
    assert list(slide_chunks(p, "L99", drop_previews=False))[-1][2].endswith("how do we train it?")


def test_chunk_text_windows_overlap_and_keep_the_text():
    text = " ".join(f"w{i}" for i in range(10))
    w = chunk_text(text, size=4, overlap=1)
    assert w == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]
    assert chunk_text(text, size=4, overlap=0)[-1] == "w8 w9"
    with pytest.raises(ValueError):
        chunk_text(text, size=4, overlap=4)


def test_build_prompt_numbers_sources_in_rank_order():
    hits = [Hit(r, 0.9, f"L0{r}-01", f"L0{r}", f"h{r}", f"text {r}") for r in (1, 2, 3)]
    user = build_prompt("Why?", hits)[1]["content"]
    assert user.index("[1] (L01-01, h1)") < user.index("[2] (L02-01, h2)") < user.index("[3] (L03-01, h3)")
    assert user.endswith("Question: Why?")


def test_retriever_refuses_an_index_built_with_another_encoder(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"embed_model": "some/other-model", "dim": 768}))
    with pytest.raises(ValueError, match="re-run rag/ingest.py"):
        rag.Retriever(tmp_path)


class FakeRetriever:
    chunks = []

    def __init__(self, top):
        self.top = top

    def search(self, q, k=4):
        return [Hit(r + 1, self.top - 0.05 * r, f"L01-0{r + 1}", "L01", "h", "t") for r in range(k)]


@pytest.fixture()
def ask(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setattr(rag, "MIN_SCORE", 0.35)     # pinned: an exported RAG_MIN_SCORE must not change these tests
    from ai01app import service
    real = service.load_services
    monkeypatch.setattr("api.main.load_services", lambda: real(rag=False))
    from api.main import STATE, app
    with TestClient(app) as c:
        def post(top, generate_fn, **body):
            STATE["services"].retriever = FakeRetriever(top)
            monkeypatch.setattr(rag, "generate", generate_fn)
            return c.post("/v1/ask", json={"question": "a question", **body}).json()
        yield post


def never(*a, **k):
    raise AssertionError("the model must not be called")


def test_off_topic_question_is_refused_without_calling_the_model(ask, monkeypatch):
    monkeypatch.delenv("RAG_MIN_SCORE", raising=False)
    spec = importlib.util.spec_from_file_location("fresh_rag", rag.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert fresh.MIN_SCORE == 0.35                   # the default calibrated with eval/calibrate.py
    r = ask(0.15, never)
    assert r["abstained"] and r["answer"] == rag.NOT_COVERED and len(r["sources"]) == 4


def test_model_failure_still_returns_the_sources(ask):
    def down(*a, **k):
        raise ConnectionError("llm not running")
    r = ask(0.8, down)
    assert r["answer"] is None and r["llm_error"] == "ConnectionError" and len(r["sources"]) == 4


def test_answer_with_valid_citation(ask):
    r = ask(0.8, lambda m, **k: ("Skip paths help [1].", {"completion_tokens": 5}, {}))
    assert r["citations_valid"] is True and not r["abstained"]


def test_gate_retrieval_counts_hits_and_precision():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    from gate import retrieval
    fake = {"q1": ["L01", "L02", "L01", "L03", "L04"], "q2": ["L09", "L09", "L02", "L09", "L09"]}
    r = retrieval(lambda q, k: [{"lesson": x} for x in fake[q][:k]], [("L01", "q1"), ("L02", "q2")])
    assert (r["recall@1"], r["recall@3"], r["precision@1"]) == (0.5, 1.0, 0.5)
