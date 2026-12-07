"""Build the RAG index from the course's slides (L66).

    python rag/ingest.py --lessons ../lessons --out artifacts/rag
    python rag/ingest.py --mode fixed --size 128 --overlap 32 --out artifacts/rag_fixed       (windows, L66 lab)
    python rag/ingest.py --mode fixed --docs "C:/notes/*.md" --out artifacts/rag_mine         (your own documents)
"""
import argparse
import datetime
import glob
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai01app.rag import EMBED_MODEL, chunk_text, slide_chunks  # noqa: E402


def records(args, spans):
    """(record, source file) for every chunk: one per slide, or fixed windows over each lecture or document."""
    if args.docs:
        files = sorted(Path(f) for f in glob.glob(args.docs, recursive=True))
    else:
        files = sorted(Path(args.lessons).glob("L*/resources/lecture*/slides.md"))
    for f in files:
        if args.docs:                      # your own files: the file name is the "lesson" label
            lesson, text = f.stem, f.read_text(encoding="utf-8")
            slides = [(f"{f.stem}-01", f.stem, text)]
        else:
            lesson = f.parts[-4].split("-")[0]
            slides = list(slide_chunks(f, lesson))
        if args.mode == "slides":
            for cid, heading, text in slides:
                yield {"id": cid, "lesson": lesson, "heading": heading, "text": text}, f
        else:                              # fixed windows over the whole lecture (or document)
            whole = " ".join(f"{h}. {t}" for _, h, t in slides)
            for i, w in enumerate(chunk_text(whole, args.size, args.overlap, spans)):
                yield {"id": f"{lesson}-{f.parent.name}-w{i:03d}", "lesson": lesson, "heading": "", "text": w}, f


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lessons", default="../lessons")
    ap.add_argument("--docs", help="glob of your own .md/.txt files (implies fixed windows)")
    ap.add_argument("--mode", choices=["slides", "fixed"], default="slides")
    ap.add_argument("--size", type=int, default=200, help="window size in word pieces (fixed mode)")
    ap.add_argument("--overlap", type=int, default=32, help="word pieces shared by neighbouring windows")
    ap.add_argument("--out", default="artifacts/rag")
    args = ap.parse_args(argv)
    if args.docs:
        args.mode = "fixed"                # your own files are cut into windows, never into slides
    import faiss
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    tok = model.tokenizer

    def spans(text):
        return list(tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)["offset_mapping"])

    chunks, files = [], set()
    for rec, f in records(args, spans):
        rec["source"] = f.as_posix() if args.docs else str(f.relative_to(Path(args.lessons).parent))
        chunks.append(rec)
        files.add(f)
    texts = [f"{c['heading']}. {c['text']}" if c["heading"] else c["text"] for c in chunks]
    n_tok = [len(tok(t, verbose=False)["input_ids"]) for t in texts]       # what the encoder sees, [CLS] and [SEP] too
    emb = model.encode(texts, normalize_embeddings=True, batch_size=64, convert_to_numpy=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "index.faiss"))
    (out / "chunks.jsonl").write_text("\n".join(json.dumps(c) for c in chunks) + "\n", encoding="utf-8")
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.read_bytes())
    limit = model.max_seq_length
    meta = {"embed_model": EMBED_MODEL, "dim": int(emb.shape[1]), "n_chunks": len(chunks), "mode": args.mode,
            "size": args.size if args.mode == "fixed" else None,
            "overlap": args.overlap if args.mode == "fixed" else None,
            "max_chunk_tokens": max(n_tok), "over_limit": sum(n > limit for n in n_tok),
            "sources_sha256": h.hexdigest(), "built_at": datetime.datetime.now().isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    lessons = sorted({c["lesson"] for c in chunks})
    print(f"{len(chunks)} chunks from {len(lessons)} lessons, dim {emb.shape[1]}, {time.time() - t0:.1f} s -> {out}")
    if meta["over_limit"]:
        print(f"warning: {meta['over_limit']} chunks over {limit} word pieces (longest {max(n_tok)}): "
              "the encoder cuts them before embedding")


if __name__ == "__main__":
    main()
