"""Fashion-MNIST as tensors, split as in L21: 60,000 training images; the 10,000 test images are cut by a seeded
permutation into validation (default 8,000) and a final test set (the rest)."""
from pathlib import Path

import torch


def load_fashion_mnist(data_dir, val_size=8000, seed=0):
    from torchvision import datasets
    root = Path(data_dir).expanduser()
    tr = datasets.FashionMNIST(root, train=True, download=True)
    te = datasets.FashionMNIST(root, train=False, download=True)
    xtr = tr.data.float().div(255).unsqueeze(1)
    xte = te.data.float().div(255).unsqueeze(1)
    perm = torch.randperm(len(xte), generator=torch.Generator().manual_seed(seed))
    iv, it = perm[:val_size], perm[val_size:]
    return (xtr, tr.targets), (xte[iv], te.targets[iv]), (xte[it], te.targets[it])
