"""Evaluation only. No imports from this file are required for prediction."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .indoor import VERSION, indoor_depth
from .metrics import Scores
from .model import load_model
from .pipeline import infer
from .train import digest

REDWOOD_SHA = "4f161ba04d81cbe628fc69dac20552749f1b255b0090fe51c766e5d02355937b"
REDWOOD_URL = "https://github.com/isl-org/open3d_downloads/releases/download/20220301-data/SampleRedwoodRGBDImages.zip"


def survey_metrics(result, reference):
    result = Path(result)
    report = json.loads((result / "result.json").read_text())
    with (
        np.load(reference, allow_pickle=False) as gt,
        np.load(result / "prediction.npz", allow_pickle=False) as prediction,
    ):
        h, w = prediction["mono"].shape[1:]

        def resize(frames):
            return np.stack(
                [
                    cv2.resize(frame, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
                    for frame in frames
                ]
            )

        z = resize(gt["depth"])
        scores = Scores()
        scores.labels(resize(gt["semantic"]), prediction["semantic"])
        out = {"semantic": scores.report()}
        for name in ("mono", "refined"):
            quality = Scores()
            quality.distances(z, prediction[name])
            out[name] = quality.report()
        centers = (gt["centers"] - gt["centers"][0]) @ gt["orient"][0]
        estimated = np.array([p["center"] for p in report["cameras"]])
        if centers.shape != estimated.shape:
            raise ValueError("Survey mismatch")
        out["camera_center_rmse_m"] = float(
            np.sqrt(((centers - estimated) ** 2).sum(axis=1).mean())
        )
        with np.load(result / "tracks.npz") as tracks:
            pixel = tracks["uv"][:, 0]
            x, y = np.rint(pixel).astype(int).T
            out["landmark_median_abs_z_error_m"] = float(
                np.median(np.abs(tracks["world"][:, 2] - z[0, y.clip(0, h - 1), x.clip(0, w - 1)]))
            )
        return out


def redwood(archive, weights, indoor=None):
    """Read an exact Open3D fixture without extracting or redistributing it."""
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != REDWOOD_SHA:
        raise ValueError("Unexpected RGB-D archive. Check the URL and version.")
    with ZipFile(archive) as data:
        info = json.loads(data.read("camera_primesense.json"))
        K = np.array(info["intrinsic_matrix"]).reshape(3, 3).T

        def read(pattern, flags):
            return np.stack(
                [
                    cv2.imdecode(np.frombuffer(data.read(pattern % i), dtype=np.uint8), flags)
                    for i in range(5)
                ]
            )

        images = read("color/%05d.jpg", cv2.IMREAD_COLOR)[:, :, :, ::-1]
        gt = read("depth/%05d.png", cv2.IMREAD_UNCHANGED).astype("f") * 0.001
    model = load_model(weights)
    _, depth = infer(images, K, model)
    metric = Scores()
    metric.distances(gt, depth)
    out = {
        "source": REDWOOD_URL,
        "archive_sha256": REDWOOD_SHA,
        "weights_sha256": digest(weights),
        "views": 5,
        "scale_alignment": False,
        "resolution": [640, 480],
        "raw": metric.report(),
    }
    if indoor is not None:
        alt = Scores()
        alt.distances(gt, indoor_depth(images, indoor, gt.shape[1:]))
        out.update(indoor=alt.report(), indoor_revision=VERSION)
    return out
