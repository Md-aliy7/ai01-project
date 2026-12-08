"""Planted on purpose (L61): a test that imports a package installed only in your own environment."""
from tabulate import tabulate

from ai01app.cnn import CLASSES


def test_class_table():
    table = tabulate(list(enumerate(CLASSES)), headers=["id", "class"])
    assert "Sneaker" in table
