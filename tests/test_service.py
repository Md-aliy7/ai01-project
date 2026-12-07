"""Fast checks that need no data set, no trained weights and no network (CI runs them on every push)."""
import io

import numpy as np
import pytest
import torch
from PIL import Image

from ai01app.cnn import CLASSES, course_cnn
from ai01app.rag import cited
from ai01app.service import MAX_IMAGE_BYTES, BadImage, Classifier, read_image


def png(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return b.getvalue()


def test_cnn_shape_and_size():
    m = course_cnn()
    assert m(torch.zeros(2, 1, 28, 28)).shape == (2, 10)
    assert sum(p.numel() for p in m.parameters()) == 20490
    assert len(CLASSES) == 10


def test_preprocess_matches_training_scale():
    x = Classifier.preprocess(Image.fromarray(np.full((56, 40, 3), 255, np.uint8)))
    assert x.shape == (1, 1, 28, 28) and float(x.min()) == 1.0
    assert float(Classifier.preprocess(Image.fromarray(np.zeros((28, 28), np.uint8)), invert=True).max()) == 1.0


def test_read_image_refuses_bad_and_large_uploads():
    assert read_image(png(np.zeros((28, 28), np.uint8))).size == (28, 28)
    with pytest.raises(BadImage):
        read_image(b"not an image")
    with pytest.raises(BadImage):
        read_image(b"\0" * (MAX_IMAGE_BYTES + 1))


def test_citations():
    assert cited("Residual paths keep gradients [1][3].", 4) == ([1, 3], True)
    assert cited("See [5].", 4) == ([5], False)
    assert cited("It has 76.1% accuracy.", 4) == ([], False)
