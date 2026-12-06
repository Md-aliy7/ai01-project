"""scripts/make_samples.py: test images for the API (added 6 Dec 2026 from the L62 review).

Writes the test files that L62 sends to the API into samples/:
    PYTHONPATH=src python scripts/make_samples.py [data_dir]

data_dir defaults to the data_dir of configs/train_cnn.yaml's default (~/ai01_env/data); torchvision downloads the
Fashion-MNIST test set there if it is missing (free, about 30 MB).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import datasets

from ai01app.clip import HELD_OUT, render

out = Path("samples")
out.mkdir(exist_ok=True)
root = Path(sys.argv[1] if len(sys.argv) > 1 else "~/ai01_env/data").expanduser()
test = datasets.FashionMNIST(root, train=False, download=True)

# the first test pictures of classes 7 (Sneaker), 1 (Trouser) and 8 (Bag), as 28 x 28 PNG
for label, name in [(7, "sneaker"), (1, "trouser"), (8, "bag")]:
    i = int((test.targets == label).nonzero()[0])
    Image.fromarray(test.data[i].numpy()).save(out / f"{name}.png")

# a yellow (3) circle (0), large, top left: one of the held-out pairs of L52, scaled to 128 x 128
assert (0, 3) in HELD_OUT
x = render(np.array([[0, 3, 1, 0]]), np.random.default_rng(0))[0].transpose(1, 2, 0)
Image.fromarray(x).resize((128, 128), Image.NEAREST).save(out / "yellow_circle.png")

# over the 2 MB upload limit: 1000 x 1000 random colours (about 3.0 MB as PNG)
noise = np.random.default_rng(1).integers(0, 256, (1000, 1000, 3), dtype=np.uint8)
Image.fromarray(noise).save(out / "big_photo.png")

# a decompression bomb: a small file (about 62 kB) that opens to 8000 x 8000 pixels, over the 4096 x 4096 limit
Image.new("L", (8000, 8000)).save(out / "bomb.png", optimize=True)

(out / "notes.txt").write_text("this is not an image\n", newline="\n")
for p in sorted(out.iterdir()):
    print(f"{p.name:18} {p.stat().st_size:>9} bytes")
