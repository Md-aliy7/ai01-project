"""Inference behind the API (L62): the course CNN, the L52 mini-CLIP and RAG retrieval, loaded once at startup.

Everything runs on the CPU. Each predictor takes plain Python or PIL inputs and returns plain Python values, so the
FastAPI layer only validates requests and shapes responses.
"""
import io
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from . import __version__
from .cnn import CLASSES, course_cnn

MAX_IMAGE_BYTES = 2 * 1024 * 1024       # uploads larger than 2 MB are refused
MAX_PIXELS = 4096 * 4096                # and so are decompression bombs


class BadImage(ValueError):
    """The upload is not an image we can read."""


def read_image(data: bytes) -> Image.Image:
    if len(data) > MAX_IMAGE_BYTES:
        raise BadImage(f"image is {len(data)} bytes; the limit is {MAX_IMAGE_BYTES}")
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise BadImage(f"not a readable image ({type(e).__name__})") from e
    return img


def latest(path_glob: Path) -> Path | None:
    found = sorted(path_glob.parent.glob(path_glob.name))
    return found[-1] if found else None


@dataclass
class Classifier:
    """The L21 CNN on 28 x 28 greyscale pictures, pixel values 0..1 (as in training)."""
    weights: Path
    model: torch.nn.Module = field(init=False)
    version: str = field(init=False)
    meta: dict = field(init=False)

    def __post_init__(self):
        saved = torch.load(self.weights, weights_only=True, map_location="cpu")
        self.model = course_cnn()
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()
        self.version = saved["version"]
        meta_file = self.weights.with_suffix(".json")
        self.meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}

    @staticmethod
    def preprocess(img: Image.Image, invert: bool = False) -> torch.Tensor:
        g = img.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)
        if invert:                      # Fashion-MNIST items are light on a dark background
            x = 1.0 - x
        return x[None, None]

    @torch.inference_mode()
    def predict(self, img: Image.Image, top_k: int = 3, invert: bool = False) -> list[dict]:
        p = torch.softmax(self.model(self.preprocess(img, invert)), dim=1)[0]
        vals, idx = p.topk(top_k)
        return [{"label": CLASSES[i], "index": int(i), "probability": round(float(v), 4)}
                for v, i in zip(vals, idx, strict=True)]


@dataclass
class Matcher:
    """The L52 mini-CLIP: which caption fits a 32 x 32 picture best."""
    checkpoint: Path

    def __post_init__(self):
        from .clip import load_clip
        self.model, self.tok, self.cfg = load_clip(self.checkpoint)

    @torch.inference_mode()
    def match(self, img: Image.Image, captions: list[str]) -> list[dict]:
        from .clip import IMG, to_float
        rgb = np.asarray(img.convert("RGB").resize((IMG, IMG), Image.Resampling.BILINEAR), dtype=np.uint8)
        x = to_float(rgb.transpose(2, 0, 1)[None].copy())
        zi = self.model.embed_image(x)
        zt = self.model.embed_text(self.tok.batch(captions, self.cfg["max_len"]))
        p = torch.softmax(self.model.scale() * zi @ zt.T, dim=1)[0]
        order = p.argsort(descending=True)
        return [{"caption": captions[i], "probability": round(float(p[i]), 4)} for i in order]


@dataclass
class Services:
    classifier: Classifier | None = None
    matcher: Matcher | None = None
    retriever: object | None = None
    loaded_seconds: float = 0.0
    errors: dict = field(default_factory=dict)

    def status(self) -> dict:
        return {"version": __version__,
                "models": {"classifier": self.classifier.version if self.classifier else None,
                           "matcher": "L52 mini-CLIP" if self.matcher else None,
                           "retriever": f"{len(self.retriever.chunks)} chunks" if self.retriever else None},
                "load_seconds": round(self.loaded_seconds, 2), "errors": self.errors}


def load_services(artifacts: Path | None = None, clip_checkpoint: Path | None = None, rag: bool = True) -> Services:
    """Load what is present; a missing model is reported in /health instead of stopping the service."""
    artifacts = Path(artifacts or os.environ.get("ARTIFACTS_DIR", "artifacts"))
    clip_checkpoint = Path(clip_checkpoint or os.environ.get("CLIP_CHECKPOINT", artifacts / "mini_clip.pt"))
    s, t0 = Services(), time.perf_counter()
    try:
        w = latest(artifacts / "cnn-*.pt")
        if w is None:
            raise FileNotFoundError(f"no cnn-*.pt in {artifacts}")
        s.classifier = Classifier(w)
    except Exception as e:      # noqa: BLE001 - reported, not fatal
        s.errors["classifier"] = str(e)
    try:
        s.matcher = Matcher(clip_checkpoint)
    except Exception as e:      # noqa: BLE001
        s.errors["matcher"] = str(e)
    if rag:
        try:
            from .rag import Retriever
            s.retriever = Retriever(artifacts / "rag")
        except Exception as e:  # noqa: BLE001
            s.errors["retriever"] = str(e)
    s.loaded_seconds = time.perf_counter() - t0
    return s
