"""Room-disjoint data splits and strict RGB-D sample validation."""

from pathlib import Path

import cv2
import numpy as np

from . import LABELS
from .render import sequence

SPLITS = {"train": (100, 160), "val": (400, 20), "test": (500, 24), "shift": (600, 24)}
SIZE = (128, 96)


def check(x, y, z, k):
    n = len(x)
    w, h = SIZE
    if n == 0 or x.shape != (n, h, w, 3) or x.dtype != np.uint8:
        raise ValueError("RGB shape or type")
    if y.shape != (n, h, w) or y.dtype != np.uint8 or not ((y < len(LABELS)) | (y == 255)).all():
        raise ValueError("Class IDs must be 0..5 or 255")
    if z.shape != (n, h, w) or not np.isfinite(z).all() or z.min() < 0:
        raise ValueError("Invalid metric depth, use 0 for missing")
    if k.shape != (n, 3, 3) or not np.isfinite(k).all() or np.any(k[:, [0, 1], [0, 1]] <= 0):
        raise ValueError("Intrinsics")
    if not ((y != 255).any(axis=(1, 2)) & (z > 0).any(axis=(1, 2))).all():
        raise ValueError("Empty targets")
    return x, y, z, k


def read_split(root, split):
    with np.load(Path(root) / f"{split}.npz", allow_pickle=False) as d:
        return check(*(d[k] for k in ("rgb", "semantic", "depth", "K")))


def create(root):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    for split, (start, count) in SPLITS.items():
        batches = [
            sample[:4]
            for seed in range(start, start + count)
            for sample in sequence(seed, shift=split == "shift")
        ]
        x, y, z, k = check(*map(np.stack, zip(*batches, strict=True)))
        np.savez(root / f"{split}.npz", rgb=x, semantic=y, depth=z, K=k)
        print(split, x.shape, np.bincount(y.ravel()).tolist(), flush=True)


def capture(path, seed=707):
    """A survey has no pose metadata in its input directory."""
    from .imaging import save_camera

    folder = Path(path)
    photos = folder / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    records = list(sequence(seed, 5, (640, 480), survey=True))
    for i, r in enumerate(records):
        if not cv2.imwrite(str(photos / f"frame-{i:02}.png"), r[0][:, :, ::-1]):
            raise OSError("Write failed")
    save_camera(folder / "camera.json", records[0][3], np.zeros(5), (640, 480))
    np.savez_compressed(
        folder / "reference.npz",
        depth=np.stack([a[2] for a in records]),
        semantic=np.stack([a[1] for a in records]),
        orient=np.stack([a[4] for a in records]),
        centers=np.stack([a[5] for a in records]),
    )
