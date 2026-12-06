"""Reproducible training run: config in, versioned artifact out (L60).

    python -m ai01app.train --config configs/train_cnn.yaml

Writes artifacts/cnn-<version>.pt (state_dict plus metadata) and artifacts/cnn-<version>.json (config, metrics,
environment, sha256 of the weights file). The best validation epoch is kept; the test set is used once, at the end.
"""
import argparse
import copy
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from . import __version__
from .cnn import CLASSES, course_cnn
from .data import load_fashion_mnist


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, x, y, bs=1000):
    model.eval()
    out = torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])
    return nn.functional.cross_entropy(out, y).item(), (out.argmax(1) == y).float().mean().item()


def train(cfg: dict) -> dict:
    seed_everything(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    (xtr, ytr), (xva, yva), (xts, yts) = load_fashion_mnist(cfg["data_dir"], cfg["val_size"], cfg["seed"])
    model = course_cnn()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 20490, n_params
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(cfg["seed"] + 1)
    history, best, best_val, best_epoch = [], None, float("inf"), 0
    t0 = time.time()
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        order = torch.randperm(len(xtr), generator=g)
        tl, n = 0.0, 0
        for i in range(0, len(xtr), cfg["batch_size"]):
            idx = order[i:i + cfg["batch_size"]]
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
            n += len(idx)
        vl, va = evaluate(model, xva, yva)
        history.append({"epoch": ep, "train_loss": round(tl / n, 4), "val_loss": round(vl, 4), "val_acc": round(va, 4)})
        print(f"epoch {ep:2d}  train {tl / n:.4f}  val {vl:.4f}  acc {va:.4f}  ({time.time() - t0:.0f} s)", flush=True)
        if vl < best_val:
            best_val, best_epoch, best = vl, ep, copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    _, test_acc = evaluate(model, xts, yts)
    return {"model": model, "history": history, "best_epoch": best_epoch, "test_acc": round(test_acc, 4),
            "n_test": len(xts), "seconds": round(time.time() - t0, 1), "n_params": n_params}


def save(result: dict, cfg: dict, out_dir: Path, version: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = out_dir / f"cnn-{version}.pt"
    torch.save({"state_dict": result["model"].state_dict(), "classes": list(CLASSES), "version": version}, weights)
    meta = {"version": version, "model": "course CNN (L21)", "classes": list(CLASSES), "config": cfg,
            "metrics": {"best_epoch": result["best_epoch"], "test_acc": result["test_acc"], "n_test": result["n_test"],
                        "history": result["history"]},
            "train_seconds": result["seconds"], "n_params": result["n_params"],
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                            "machine": platform.machine()},
            "sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}
    (out_dir / f"cnn-{version}.json").write_text(json.dumps(meta, indent=2))
    return weights


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_cnn.yaml")
    ap.add_argument("--version", default=__version__)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    result = train(cfg)
    path = save(result, cfg, Path(cfg["out_dir"]), args.version)
    print(f"best epoch {result['best_epoch']}, test accuracy {result['test_acc']} "
          f"on {result['n_test']} images -> {path}")


if __name__ == "__main__":
    main()
