"""The API end to end with a randomly initialised CNN (no download, no training)."""
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from ai01app.cnn import CLASSES, course_cnn


@pytest.fixture()
def client(tmp_path, monkeypatch):
    torch.manual_seed(0)
    torch.save({"state_dict": course_cnn().state_dict(), "classes": list(CLASSES), "version": "test"},
               tmp_path / "cnn-test.pt")
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setenv("CLIP_CHECKPOINT", str(tmp_path / "missing.pt"))
    from ai01app import service
    real = service.load_services
    monkeypatch.setattr("api.main.load_services", lambda: real(rag=False))
    from api.main import app
    with TestClient(app) as c:
        yield c


def _png():
    b = io.BytesIO()
    Image.fromarray(np.zeros((28, 28), np.uint8)).save(b, "PNG")
    return b.getvalue()


def test_health_reports_what_is_loaded(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["models"]["classifier"] == "test"
    assert "matcher" in h["errors"]


def test_classify(client):
    r = client.post("/v1/classify", files={"file": ("x.png", _png(), "image/png")}, data={"top_k": 3})
    assert r.status_code == 200
    p = r.json()["predictions"]
    assert len(p) == 3 and 0 < sum(x["probability"] for x in p) <= 1.0001
    assert "X-Process-Time-Ms" in r.headers


def test_bad_upload_is_422_and_missing_model_is_503(client):
    assert client.post("/v1/classify", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 422
    assert client.post("/v1/match", files={"file": ("x.png", _png(), "image/png")},
                       data={"captions": ["a", "b"]}).status_code == 503
    assert client.post("/v1/ask", json={"question": "what is a tensor?"}).status_code == 503


def test_classes(client):
    assert client.get("/v1/classes").json()["classes"][7] == "Sneaker"
