"""Self-contained local viewer. No client-side telemetry or third-party resources."""

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from . import COLORS, LABELS


def binary(x):
    return base64.b64encode(x).decode("ascii")


def jpeg(image):
    ok, encoded = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError("JPEG encoding failed")
    return "data:image/jpeg;base64," + binary(encoded)


def export(path, small, photos, probs, z, support, cloud, report):
    root = Path(__file__).parent / "viewer"
    if not (root / "index.html").exists():
        raise FileNotFoundError("Viewer assets missing")
    info = dict(
        width=small.shape[2],
        height=small.shape[1],
        stats=report,
        labels=LABELS,
        colors=COLORS,
        photos=[jpeg(x) for x in photos],
        mask=binary(probs.argmax(-1).astype("uint8").tobytes()),
        depth=binary(np.clip(np.rint(z * 1000), 1, 65535).astype("<u2").tobytes()),
        support=binary(support.tobytes()),
    )
    if cloud is not None:
        # Bounded deterministic preview. The PLY retains all measured voxels.
        ids = np.linspace(0, len(cloud.xyz) - 1, min(len(cloud.xyz), 48000), dtype=int)
        info.update(
            xyz=binary(cloud.xyz[ids].astype("<f4").tobytes()),
            rgb=binary(cloud.rgb[ids].tobytes()),
            groups=binary(cloud.labels[ids].tobytes()),
            votes=binary(cloud.views[ids].tobytes()),
        )
    raw = (
        (root / "index.html")
        .read_text(encoding="utf-8")
        .replace("/*CSS*/", (root / "style.css").read_text(encoding="utf-8"))
        .replace("/*APP*/", (root / "app.js").read_text(encoding="utf-8"))
    )
    data = json.dumps(info, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    Path(path).write_text(raw.replace("/*DATA*/", data), encoding="utf-8")
