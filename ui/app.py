"""The course models in a browser (L63): a Streamlit front end that talks only to the FastAPI service.

    API_URL=http://localhost:8000 streamlit run ui/app.py

The UI holds no model: every prediction is one HTTP request to the API, so the two scale and deploy separately.
"""
import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://api:8000")
TIMEOUT = 120

st.set_page_config(page_title="AI01 course models", layout="centered")
st.title("AI01 course models")


@st.cache_data(ttl=30)
def health():
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        return {"status": "unreachable", "error": type(e).__name__}


h = health()
with st.sidebar:
    st.subheader("Service")
    st.write(f"API: `{API_URL}`")
    st.json(h, expanded=False)

tab_cls, tab_match, tab_ask = st.tabs(["Classify clothing", "Match a caption", "Ask the course"])

with tab_cls:
    st.write("The CNN from L21, trained on Fashion-MNIST (28 x 28 greyscale).")
    up = st.file_uploader("Image", type=["png", "jpg", "jpeg"], key="cls")
    invert = st.checkbox("Invert (dark item on a light background)")
    if up and st.button("Classify"):
        r = requests.post(f"{API_URL}/v1/classify", timeout=TIMEOUT,
                          files={"file": (up.name, up.getvalue(), up.type)},
                          data={"top_k": 3, "invert": str(invert).lower()})
        if r.ok:
            st.image(up, width=160)
            for p in r.json()["predictions"]:
                st.progress(p["probability"], text=f"{p['label']}: {p['probability']:.1%}")
        else:
            st.error(f"{r.status_code}: {r.json().get('detail')}")

with tab_match:
    st.write("The mini-CLIP from L52: which caption fits a small shape picture best.")
    up = st.file_uploader("Image", type=["png", "jpg", "jpeg"], key="match")
    caps = st.text_area("Captions, one per line", "a yellow circle\na yellow square\na red circle\na blue triangle")
    if up and st.button("Match"):
        lines = [c for c in caps.splitlines() if c.strip()]
        r = requests.post(f"{API_URL}/v1/match", timeout=TIMEOUT,
                          files={"file": (up.name, up.getvalue(), up.type)}, data={"captions": lines})
        if r.ok:
            st.image(up, width=160)
            for p in r.json():
                st.progress(p["probability"], text=f"{p['caption']}: {p['probability']:.1%}")
        else:
            st.error(f"{r.status_code}: {r.json().get('detail')}")

with tab_ask:
    st.write("Questions answered from the course's own slides, with numbered sources (RAG, L66).")
    q = st.text_input("Question", "How does a residual connection help a deep network train?")
    k = st.slider("Sources to retrieve", 1, 8, 4)
    if st.button("Ask"):
        with st.spinner("Retrieving and generating on the CPU ..."):
            r = requests.post(f"{API_URL}/v1/ask", json={"question": q, "k": k}, timeout=TIMEOUT)
        if not r.ok:
            st.error(f"{r.status_code}: {r.json().get('detail')}")
        else:
            out = r.json()
            if out["answer"]:
                st.markdown(out["answer"])
                if out["citations_valid"] is False:
                    st.warning("The answer cites a source number that was not retrieved.")
            else:
                st.info(f"No generated answer ({out.get('llm_error') or 'generation off'}); the sources are below.")
            for s in out["sources"]:
                st.write(f"[{s['rank']}] {s['lesson']} · {s['heading']} (score {s['score']:.2f})")
