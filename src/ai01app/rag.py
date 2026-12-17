"""Retrieval-Augmented Generation over the course's own slides (L66).

Index: one chunk per slide (heading + text), embedded with a small sentence-embedding model, L2-normalised, searched
by inner product in FAISS (exact search, IndexFlatIP). Generation: an OpenAI-compatible chat endpoint (llama.cpp's
server in the compose file) asked to answer only from the numbered sources and to cite them as [1], [2], ...
"""
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_URL = os.environ.get("LLM_URL", "http://llm:8080")
# Below this top-1 cosine the API answers NOT_COVERED without calling the model (calibrated in L66: eval/calibrate.py).
# RAG_MIN_SCORE=0 switches abstention off (the "before" of L66-13; Part 2's L76 baseline).
MIN_SCORE = float(os.environ.get("RAG_MIN_SCORE", "0.35"))
NOT_COVERED = "The course notes do not cover this question."

SYSTEM = ("You answer questions about a deep learning course. Use only the numbered sources. Cite every claim with "
          "its source number in square brackets, like [2]. If the sources do not contain the answer, say that the "
          "course notes do not cover it.")


PREVIEW = re.compile(r"^(next( lesson)?\s*:|the next lesson asks)", re.I)


def slide_chunks(slides_path: Path, lesson: str, drop_previews: bool = True):
    """Yield (chunk_id, heading, text) per '## Lxx-yy' section of a course slides.md file.

    drop_previews: leave out a recap's "Next: <next lesson's question>" line. Kept, it makes every recap chunk the
    best match for the NEXT lesson's question (measured: 15 of 22 top-1 misses in the M11 gate)."""
    text = slides_path.read_text(encoding="utf-8")
    for sec in re.split(r"^## ", text, flags=re.M)[1:]:
        lines = sec.splitlines()
        cid = lines[0].strip()
        heading, body = "", []
        for ln in lines[1:]:
            if ln.startswith("> heading:"):
                heading = ln.split(":", 1)[1].strip()
            elif ln.startswith((">", "@")) or not ln.strip():
                continue
            else:
                line = ln.lstrip("\"&~% ").strip()
                if not (drop_previews and PREVIEW.match(line)):
                    body.append(line)
        if body:
            yield cid, heading, " ".join(body)


def chunk_text(text: str, size: int = 200, overlap: int = 32, spans=None):
    """Cut a long text into windows of `size` tokens, each sharing `overlap` tokens with the one before (L66).

    spans(text) returns the (start, end) character span of every token; the default counts words, ingest.py passes
    the encoder's word pieces, so size counts what the encoder counts. Each window is a slice of the original text."""
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    sp = spans(text) if spans else [m.span() for m in re.finditer(r"\S+", text)]
    step, out = size - overlap, []
    for i in range(0, max(len(sp) - overlap, 1), step):
        w = sp[i:i + size]
        if w:
            out.append(text[w[0][0]:w[-1][1]])
    return out


@dataclass
class Hit:
    rank: int
    score: float
    id: str
    lesson: str
    heading: str
    text: str


class Retriever:
    def __init__(self, index_dir: Path, model_name: str = EMBED_MODEL):
        import faiss
        from sentence_transformers import SentenceTransformer
        index_dir = Path(index_dir)
        meta_path = index_dir / "meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        if self.meta.get("embed_model", model_name) != model_name:     # the embedding contract (L66-10)
            raise ValueError(f"index built with {self.meta['embed_model']}, EMBED_MODEL is {model_name}: "
                             "re-run rag/ingest.py")
        self.chunks = [json.loads(line) for line in
                       (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.index = faiss.read_index(str(index_dir / "index.faiss"))
        self.model = SentenceTransformer(model_name, device="cpu")
        if self.index.d != self.model.get_embedding_dimension():
            raise ValueError(f"index dim {self.index.d} != encoder dim: re-run rag/ingest.py")

    def embed(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    def search(self, query: str, k: int = 4):
        scores, ids = self.index.search(self.embed([query]), k)
        return [Hit(r + 1, float(s), **{f: self.chunks[i][f] for f in ("id", "lesson", "heading", "text")})
                for r, (s, i) in enumerate(zip(scores[0], ids[0], strict=True))]


def build_prompt(question: str, hits):
    sources = "\n\n".join(f"[{h.rank}] ({h.id}, {h.heading}) {h.text}" for h in hits)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"}]


def generate(messages, max_tokens=200, timeout=120):
    import requests
    r = requests.post(f"{LLM_URL}/v1/chat/completions", timeout=timeout,
                      json={"messages": messages, "max_tokens": max_tokens, "temperature": 0.2})
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"], data.get("usage", {}), data.get("timings", {})


def cited(answer: str, n_sources: int):
    """Source numbers cited in the answer, and whether every citation points at a retrieved source."""
    nums = sorted({int(x) for x in re.findall(r"\[(\d+)\]", answer)})
    return nums, bool(nums) and all(1 <= n <= n_sources for n in nums)
