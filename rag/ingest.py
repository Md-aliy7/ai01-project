"""Build the RAG index from the course's slides (L66).

    python rag/ingest.py --lessons ../lessons --out artifacts/rag
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai01app.rag import EMBED_MODEL, slide_chunks  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lessons", default="../lessons")
    ap.add_argument("--out", default="artifacts/rag")
    args = ap.parse_args(argv)
    import faiss
    from sentence_transformers import SentenceTransformer
    chunks = []
    for slides in sorted(Path(args.lessons).glob("L*/resources/lecture*/slides.md")):
        lesson = slides.parts[-4].split("-")[0]
        for cid, heading, text in slide_chunks(slides, lesson):
            chunks.append({"id": cid, "lesson": lesson, "heading": heading, "text": text,
                           "source": str(slides.relative_to(Path(args.lessons).parent))})
    t0 = time.time()
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    emb = model.encode([f"{c['heading']}. {c['text']}" for c in chunks], normalize_embeddings=True,
                       batch_size=64, convert_to_numpy=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "index.faiss"))
    (out / "chunks.jsonl").write_text("\n".join(json.dumps(c) for c in chunks) + "\n")
    lessons = sorted({c["lesson"] for c in chunks})
    print(f"{len(chunks)} chunks from {len(lessons)} lessons, dim {emb.shape[1]}, {time.time() - t0:.1f} s -> {out}")


if __name__ == "__main__":
    main()
