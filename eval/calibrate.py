"""Calibrate the abstention threshold RAG_MIN_SCORE (L66): top-1 scores of in-scope against off-topic questions.

    PYTHONPATH=src python eval/calibrate.py --index artifacts/rag --curriculum ../plan/curriculum.json

In scope: the lesson questions of eval/gate.py; off topic: eval/offtopic.txt (or --qset with in_scope false rows).
For each threshold: false refusals (in-scope questions it would refuse) and false answers (off-topic ones it lets in).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate import qset, questions  # noqa: E402


def top1(r, qs):
    return [r.search(q, 1)[0].score for q in qs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="artifacts/rag")
    ap.add_argument("--curriculum", default="../plan/curriculum.json")
    ap.add_argument("--lessons", default="../lessons")
    ap.add_argument("--offtopic", default="eval/offtopic.txt")
    ap.add_argument("--qset", help="your own questions (JSON lines with in_scope true/false)")
    a = ap.parse_args()
    from ai01app.rag import Retriever
    if a.qset:
        ins, outs = qset(a.qset)
    else:
        ins = questions(a.curriculum, a.lessons)
        outs = [q for q in Path(a.offtopic).read_text(encoding="utf-8").splitlines() if q.strip()]
    r = Retriever(a.index)
    s_in, s_out = top1(r, [q for _, q in ins]), top1(r, outs)
    print(f"in scope  n={len(s_in):3d}  top-1 min {min(s_in):.2f}  max {max(s_in):.2f}")
    print(f"off topic n={len(s_out):3d}  top-1 min {min(s_out):.2f}  max {max(s_out):.2f}")
    print("threshold  false refusals  false answers")
    for t in (0.20, 0.25, 0.30, 0.35, 0.40):
        fr, fa = sum(s < t for s in s_in), sum(s >= t for s in s_out)
        print(f"  {t:.2f}      {fr:2d}/{len(s_in)}          {fa:2d}/{len(s_out)}")


if __name__ == "__main__":
    main()
