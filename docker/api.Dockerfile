# syntax=docker/dockerfile:1
# The inference API: course CNN, mini-CLIP and RAG retrieval in one CPU process (L64).
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 ARTIFACTS_DIR=/app/artifacts
WORKDIR /app
COPY requirements/api.txt requirements/api.txt
# extra_ca: an optional build secret for networks behind a TLS-inspecting proxy (never stored in the image).
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi; \
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements/api.txt
# Bake the embedding model into the image, so the container needs no network at run time.
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export REQUESTS_CA_BUNDLE=/run/secrets/extra_ca SSL_CERT_FILE=/run/secrets/extra_ca; fi; \
    HF_HUB_OFFLINE=0 python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
COPY src src
COPY api api
RUN useradd --create-home --uid 10001 app
USER app
ENV PYTHONPATH=/app/src:/app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
