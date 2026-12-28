"""Convert grouped, registered RGB-D images with semantic masks to training data."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .dataset import SIZE, check
from .imaging import files, load_camera, rgb, scale_camera


def single(directory, file):
    k, dist, shape = load_camera(directory / "camera.json")
    if dist.any():
        raise ValueError("RGB-D pairs must already be undistorted and registered")
    x = rgb(file)
    labels = directory / "classes" / (file.stem + ".png")
    depth = directory / "depth_mm" / (file.stem + ".png")
    if not labels.is_file() or not depth.is_file():
        raise ValueError("Incomplete RGB-D pair")
    y = cv2.imread(str(labels), cv2.IMREAD_UNCHANGED)
    z = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED)
    if y is None or z is None or y.dtype != np.uint8 or z.dtype != np.uint16:
        raise ValueError("Expected uint8 IDs and uint16 depth in millimetres")
    if x.shape[:2] != y.shape or y.shape != z.shape or shape != y.shape[::-1]:
        raise ValueError("Unregistered frame dimensions")
    if not ((y < 6) | (y == 255)).all():
        raise ValueError("Remap semantic IDs to 0..5 or 255")
    if shape[0] * SIZE[1] != shape[1] * SIZE[0]:
        raise ValueError("Prepare training images with 4:3 aspect ratio")
    return (
        cv2.resize(x, SIZE, interpolation=cv2.INTER_AREA),
        cv2.resize(y, SIZE, interpolation=cv2.INTER_NEAREST_EXACT),
        cv2.resize(z, SIZE, interpolation=cv2.INTER_NEAREST_EXACT).astype(np.float32) / 1000,
        scale_camera(k, shape, SIZE),
    )


def convert(source, out):
    """Enforce room-level disjointness and reject exact image leakage."""
    source, out = Path(source), Path(out)
    if out.exists():
        raise ValueError("Select an unused destination")
    seen = set()
    used = {}
    sets = {}
    for name in ("train", "val", "test"):
        directory = source / name
        if not directory.is_dir():
            raise ValueError(f"Missing {name} partition")
        samples = []
        for room in sorted(directory.iterdir()):
            if not room.is_dir():
                continue
            key = room.name.casefold()
            if key in seen:
                raise ValueError("Same room ID in multiple partitions")
            seen.add(key)
            for file in files(room / "rgb", 10000):
                row = single(room, file)
                digest = hashlib.sha256(row[0].tobytes()).hexdigest()
                if used.setdefault(digest, name) != name:
                    raise ValueError("An RGB frame occurs in multiple partitions")
                samples.append(row)
        if not samples:
            raise ValueError(f"Empty {name} partition")
        sets[name] = check(*map(np.stack, zip(*samples, strict=True)))
    out.mkdir(parents=True)
    for name, (x, y, z, k) in sets.items():
        np.savez(out / f"{name}.npz", rgb=x, semantic=y, depth=z, K=k)
    return {name: len(split[0]) for name, split in sets.items()}
