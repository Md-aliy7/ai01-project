"""Cheap answer checks for the gate's generation rows (L66): supported by the cited sources? about the question?

    PYTHONPATH=src python eval/faith.py eval/gate_today.json --index artifacts/rag [--hand eval/hand_labels.json]

supported: every answer sentence has a cosine of at least --support (0.5) with one of the sources it cites (all four
if it cites none), with the same encoder as the index. about: cosine(question, answer) of at least --about (0.5).
Both are rough embedding proxies for faithfulness and answer relevance, not a judge: compare them with your own reading
(--hand: {"L05": {"faithful": true, "answers": true}, ...}) before you trust them.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate import questions  # noqa: E402


def sentences(answer):
    text = re.sub(r"\[\d+\]|\(L\d+-\w+, [^)]*\)", " ", answer or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 3]


JUDGE = ("Consider the given context and following statements, then determine whether they are supported by the "
         "information present in the context. Reply with one word: Yes or No.")


def judge(context, sents):
    from ai01app.rag import generate
    msg = [{"role": "system", "content": JUDGE},
           {"role": "user", "content": f"Context:\n{context}\n\nStatements:\n" + "\n".join(sents)}]
    return generate(msg, max_tokens=3)[0].strip().lower().startswith("yes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gate_json")
    ap.add_argument("--index", default="artifacts/rag")
    ap.add_argument("--curriculum", default="../plan/curriculum.json")
    ap.add_argument("--lessons", default="../lessons")
    ap.add_argument("--hand", help="your own labels, to measure agreement")
    ap.add_argument("--support", type=float, default=0.5)
    ap.add_argument("--about", type=float, default=0.5)
    ap.add_argument("--judge", action="store_true", help="also ask the local LLM (LLM_URL) the Ragas question")
    a = ap.parse_args()
    from ai01app.rag import Retriever
    r = Retriever(a.index)
    text = {c["id"]: c["text"] for c in r.chunks}
    asked = dict(questions(a.curriculum, a.lessons)) if Path(a.curriculum).exists() else {}
    hand = json.loads(Path(a.hand).read_text(encoding="utf-8")) if a.hand else {}
    rows = [x for x in json.loads(Path(a.gate_json).read_text(encoding="utf-8"))["generation"]["rows"]
            if x["answer"] and not x.get("abstained")]
    agree, n = {"faithful": 0, "answers": 0}, 0
    print("lesson  support  about  supported  about_q   hand")
    for x in rows:
        q = x.get("question") or asked[x["lesson"]]
        ids = x.get("sources") or [h.id for h in r.search(q, 4)]       # older gate files: retrieve again
        nums = [int(m) for m in re.findall(r"\[(\d+)\]", x["answer"]) if 1 <= int(m) <= len(ids)]
        src = [text[ids[i - 1]] for i in sorted(set(nums))] or [text[i] for i in ids]
        sents = sentences(x["answer"]) or [x["answer"]]
        e_s, e_c, e_qa = r.embed(sents), r.embed(src), r.embed([q, x["answer"]])
        support = float((e_s @ e_c.T).max(axis=1).min())
        about = float(e_qa[0] @ e_qa[1])
        lab = {"faithful": support >= a.support, "answers": about >= a.about}
        if a.judge:                        # a 0.5B judge is weak: count its agreement, never trust it blindly
            lab["faithful"] = judge("\n\n".join(src), sents)
        h = hand.get(x["lesson"])
        if h:
            n += 1
            for k in agree:
                agree[k] += lab[k] == h[k]
        print(f"{x['lesson']:6s}  {support:6.2f}  {about:5.2f}  {str(lab['faithful']):9s}  {str(lab['answers']):8s}"
              f"  {h if h else '-'}")
    if n:
        print(f"agreement with your labels: supported {agree['faithful']}/{n}, "
              f"about the question {agree['answers']}/{n}")


if __name__ == "__main__":
    main()
