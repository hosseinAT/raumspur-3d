"""Shared-camera image intake and chessboard calibration."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def files(root, limit=20):
    root = Path(root)
    if not root.is_dir():
        raise ValueError("Image directory required")
    result = sorted(p for p in root.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not 1 <= len(result) <= limit:
        raise ValueError(f"Expected 1..{limit} images")
    return result


def rgb(path):
    with Image.open(path) as im:
        if im.width * im.height > 32_000_000 or min(im.size) < 72:
            raise ValueError("Invalid image dimensions")
        if im.getexif().get(274, 1) != 1:
            raise ValueError("Rotate pixels and strip EXIF before calibration and import")
        return np.asarray(im.convert("RGB"))


def validate(k, d, wh):
    w, h = wh
    if w < 72 or h < 72 or k.shape != (3, 3) or d.size not in (4, 5, 8, 12, 14):
        raise ValueError("Invalid calibration format")
    if not np.isfinite(k).all() or not np.isfinite(d).all() or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError("Non-finite or non-pinhole camera")
    if not (
        0 < k[0, 2] < w
        and 0 < k[1, 2] < h
        and k[0, 0] > 0
        and k[1, 1] > 0
        and k[0, 1] == k[1, 0] == 0
    ):
        raise ValueError("Check focal lengths, skew and principal point")


def save_camera(path, k, d, size):
    validate(k, d, size)
    Path(path).write_text(
        json.dumps(
            dict(width=size[0], height=size[1], K=k.tolist(), distortion=d.ravel().tolist()),
            indent=2,
        )
        + "\n"
    )


def load_camera(path):
    info = json.loads(Path(path).read_text())
    k = np.array(info["K"], dtype="d")
    d = np.array(info["distortion"], dtype="d").ravel()
    wh = int(info["width"]), int(info["height"])
    validate(k, d, wh)
    return k, d, wh


def scale_camera(k, old, new):
    """Match OpenCV's pixel-centre convention for resize."""
    sx, sy = new[0] / old[0], new[1] / old[1]
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]]) @ k


def frames(folder, calibration, max_side=1280):
    k, d, wh = load_camera(calibration)
    if not 240 <= max_side <= 2048:
        raise ValueError("max_side must be 240..2048")
    scale = min(1.0, max_side / max(wh))
    out = tuple(round(s * scale) for s in wh)
    stack = []
    for path in files(folder, 12):
        im = rgb(path)
        if im.shape[:2] != wh[::-1]:
            raise ValueError(f"{path.name} differs from calibrated size")
        if d.any():
            im = cv2.undistort(im, k, d)
        stack.append(cv2.resize(im, out, interpolation=cv2.INTER_AREA))
    return np.stack(stack), scale_camera(k, wh, out)


def calibrate(root, cols, rows, spacing_mm, path):
    if not (3 <= cols <= 30 and 3 <= rows <= 30 and 0 < spacing_mm < 500):
        raise ValueError("Checkerboard parameters")
    world = np.zeros((cols * rows, 3), np.float32)
    world[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * (spacing_mm / 1000)
    corners = []
    rejected = []
    size = None
    for p in files(root, 60):
        gray = cv2.cvtColor(rgb(p), cv2.COLOR_RGB2GRAY)
        if size and size != gray.shape[::-1]:
            raise ValueError("Checkerboard sizes differ")
        size = gray.shape[::-1]
        ok, pts = cv2.findChessboardCornersSB(
            gray, (cols, rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if ok:
            corners.append(pts)
        else:
            rejected.append(p.name)
    if len(corners) < 7:
        raise ValueError("Need at least seven successful board views")
    board = [world] * len(corners)
    rms, k, d, rot, trans = cv2.calibrateCamera(board, corners, size, None, None)
    errors = []
    for p, r, t in zip(corners, rot, trans, strict=True):
        projected = cv2.projectPoints(world, r, t, k, d)[0]
        errors.append(float(np.sqrt(((p - projected) ** 2).sum(axis=-1).mean())))
    if not np.isfinite(rms) or rms > 2 or max(errors) > 3 or max(k[0, 0], k[1, 1]) > 5 * max(size):
        raise ValueError("Calibration unstable. Repeat with tilted, sharp views.")
    save_camera(path, k, d, size)
    return dict(rms_px=rms, views=len(corners), errors_px=errors, rejected=rejected)
