"""The M11 CPU gate: latency, retrieval quality and generation speed of the running system (compose stack).

    docker run --rm --network m11-reference_default -v "$PWD/..:/course" -v ~/ai01_env/data:/data \
        -w /course/m11-reference ai01/ai01-api:dev python eval/gate.py --api http://api:8000 --out eval/gate.json

Retrieval: every lesson question in plan/curriculum.json whose lesson has slides is asked; a hit is a retrieved chunk
from that lesson (recall@k). Generation: a fixed sample of those questions goes through /v1/ask with the local LLM.

Retrieval only, no API and no data set (L66; CI or a lab): an index directory is searched in this process, and the
run fails (exit 1) below a recall@3 floor. --qset takes your own questions (one JSON object per line: question, lesson,
in_scope).
    PYTHONPATH=src python eval/gate.py --only retrieval --index artifacts/rag --min-recall3 0.85
"""
import argparse
import io
import json
import os
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import requests
from PIL import Image


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 1)


def classify_latency(api, data_dir, n):
    from ai01app.data import load_fashion_mnist
    (_, _), (_, _), (xt, yt) = load_fashion_mnist(data_dir)
    ms, ok = [], 0
    for i in range(n):
        b = io.BytesIO()
        Image.fromarray((xt[i, 0].numpy() * 255).astype(np.uint8)).save(b, "PNG")
        t0 = time.perf_counter()
        r = requests.post(f"{api}/v1/classify", files={"file": ("x.png", b.getvalue(), "image/png")}, timeout=30)
        ms.append((time.perf_counter() - t0) * 1000)
        ok += r.json()["predictions"][0]["index"] == int(yt[i])
    return {"n": n, "top1": round(ok / n, 3), "p50_ms": pct(ms, 50), "p95_ms": pct(ms, 95)}


def questions(curriculum, lessons_dir):
    have = {p.name.split("-")[0] for p in Path(lessons_dir).glob("L*") if list(p.glob("resources/lecture*/slides.md"))}
    c = json.loads(Path(curriculum).read_text(encoding="utf-8"))
    return [(lesson["id"], lesson["question"]) for m in c["modules"] for lesson in m["lessons"] if lesson["id"] in have]


def qset(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(r.get("lesson"), r["question"]) for r in rows if r.get("in_scope", True)], \
        [r["question"] for r in rows if not r.get("in_scope", True)]


def searcher(api, index):
    """sources(question, k) -> [{lesson, score, ...}], through the API or, with --index, in this process."""
    if index:
        from ai01app.rag import Retriever
        r = Retriever(index)
        return lambda q, k: [vars(h) for h in r.search(q, k)]
    return lambda q, k: requests.post(f"{api}/v1/ask", json={"question": q, "k": k, "generate": False},
                                      timeout=30).json()["sources"]


def retrieval(sources, qs, ks=(1, 3, 5)):
    kmax, hits, prec, ms = max(ks), {k: 0 for k in ks}, {k: 0.0 for k in ks}, []
    for lid, q in qs:
        t0 = time.perf_counter()
        got = [s["lesson"] for s in sources(q, kmax)]
        ms.append((time.perf_counter() - t0) * 1000)
        for k in ks:
            hits[k] += lid in got[:k]
            prec[k] += got[:k].count(lid) / k
    return {"n": len(qs), **{f"recall@{k}": round(hits[k] / len(qs), 3) for k in ks},
            **{f"precision@{k}": round(prec[k] / len(qs), 3) for k in ks},
            "p50_ms": pct(ms, 50), "p95_ms": pct(ms, 95)}


def generation(api, qs, n):
    rows = []
    for lid, q in qs[:: max(1, len(qs) // n)][:n]:
        t0 = time.perf_counter()
        r = requests.post(f"{api}/v1/ask", json={"question": q, "k": 4}, timeout=300).json()
        rows.append({"lesson": lid, "question": q, "sources": [s["id"] for s in r["sources"]],
                     "seconds": round(time.perf_counter() - t0, 1), "answer": r["answer"],
                     "citations_valid": r["citations_valid"], "usage": r["usage"], "llm_error": r["llm_error"],
                     "abstained": r.get("abstained", False), "retrieved": [s["lesson"] for s in r["sources"]]})
    ok = [x for x in rows if x["answer"] and not x["abstained"]]
    toks = [x["usage"].get("completion_tokens", 0) for x in ok]
    secs = [x["seconds"] for x in ok]
    return {"n": len(rows), "answered": len(ok), "abstained": sum(x["abstained"] for x in rows),
            "citations_valid": sum(bool(x["citations_valid"]) for x in ok),
            "median_seconds": round(statistics.median(secs), 2) if secs else None,
            "completion_tokens_per_second_overall": round(sum(toks) / sum(secs), 1) if secs else None,
            "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://api:8000")
    ap.add_argument("--data", default="/data")
    ap.add_argument("--curriculum", default="../plan/curriculum.json")
    ap.add_argument("--lessons", default="../lessons")
    ap.add_argument("--n-classify", type=int, default=200)
    ap.add_argument("--n-generate", type=int, default=8)
    ap.add_argument("--out", default="eval/gate.json")
    ap.add_argument("--only", choices=["all", "retrieval"], default="all")
    ap.add_argument("--index", help="search this index directory in-process instead of the API (retrieval only)")
    ap.add_argument("--qset", help="your own questions, JSON lines: question, lesson, in_scope")
    ap.add_argument("--min-recall3", type=float, help="exit 1 when recall@3 is below this floor")
    a = ap.parse_args()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    out = {"measured": {"utc": datetime.now(UTC).isoformat(timespec="seconds"), "cpus": cpus,   # where and when (L67)
                        "platform": platform.platform()}}
    if a.only == "all":
        out["health"] = requests.get(f"{a.api}/health", timeout=10).json()
        out["classify"] = classify_latency(a.api, a.data, a.n_classify)
    qs, _ = qset(a.qset) if a.qset else (questions(a.curriculum, a.lessons), [])
    out["retrieval"] = retrieval(searcher(a.api, a.index), qs)
    if a.only == "all":
        out["generation"] = generation(a.api, qs, a.n_generate)
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "generation"}, indent=2))
    if "generation" in out:
        print(json.dumps({k: v for k, v in out["generation"].items() if k != "rows"}, indent=2))
    if a.min_recall3 is not None and out["retrieval"]["recall@3"] < a.min_recall3:
        print(f"FAIL: recall@3 {out['retrieval']['recall@3']} < {a.min_recall3}")
        sys.exit(1)


if __name__ == "__main__":
    main()
