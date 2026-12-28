"""End-to-end import. This module never reads reference poses or test labels."""

from pathlib import Path

import cv2
import numpy as np

from . import COLORS
from .dataset import SIZE
from .fusion import describe, fuse, write_ply
from .imaging import frames, scale_camera
from .model import features, load_model, predict
from .sfm import reconstruct
from .stereo import dense
from .train import digest, write


def downsample(images, K, side=320):
    h, w = images.shape[1:3]
    scale = min(1.0, side / max(w, h))
    out = (round(w * scale), round(h * scale))
    return np.stack(
        [cv2.resize(x, out, interpolation=cv2.INTER_AREA) for x in images]
    ), scale_camera(K, (w, h), out)


def infer(images, K, model):
    """Letterbox arbitrary aspect ratios. Remove all padding before fusion."""
    n, h, w, _ = images.shape
    scale = min(SIZE[0] / w, SIZE[1] / h)
    dw, dh = round(scale * w), round(scale * h)
    if min(dw, dh) < 20:
        raise ValueError("Panoramas are unsupported")
    left = (SIZE[0] - dw) // 2
    top = (SIZE[1] - dh) // 2
    newk = scale_camera(K, (w, h), (dw, dh))
    newk[0, 2] += left
    newk[1, 2] += top
    crop = np.s_[top : top + dh, left : left + dw]
    inputs = np.full((n, SIZE[1], SIZE[0], 3), 128, np.uint8)
    for i, im in enumerate(images):
        inputs[i][crop] = cv2.resize(im, (dw, dh), interpolation=cv2.INTER_AREA)
    probs, depth = predict(model, features(inputs, np.repeat(newk[None], n, axis=0)))

    def restore(values):
        return np.stack(
            [cv2.resize(v[crop], (w, h), interpolation=cv2.INTER_LINEAR) for v in values]
        )

    return restore(probs.transpose(0, 2, 3, 1)), restore(depth)


def output_images(out, images, probs, z):
    for i, im in enumerate(images):
        label = probs[i].argmax(axis=-1).astype("uint8")
        for what, data in (
            ("rgb", im[:, :, ::-1]),
            ("id", label),
            ("labels", np.uint8(COLORS)[label][:, :, ::-1]),
            ("depth_mm", np.rint(z[i] * 1000).clip(1, 65535).astype("uint16")),
        ):
            if not cv2.imwrite(str(out / f"{i:02}_{what}.png"), data):
                raise OSError("Image export failed")


def run(
    folder,
    calibration,
    model_path,
    out,
    baseline=None,
    voxel=0.04,
    optimize=True,
    indoor=None,
    synthetic=False,
):
    from .report import export

    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new, empty output directory")
    photos, K = frames(folder, calibration)
    if len(photos) > 1 and baseline is None:
        raise ValueError("Measure distance between first and last optical centres in metres")
    if len(photos) == 1 and baseline is not None:
        raise ValueError("A single image has no baseline")
    survey = reconstruct(photos, K, baseline, optimize) if len(photos) > 1 else None
    images, k = downsample(photos, K)
    probs, mono = infer(images, k, load_model(model_path))
    report = {
        "mode": "multiview" if survey else "monocular",
        "weights_sha256": digest(model_path),
        "K_preview": k.tolist(),
        "K_sfm": K.tolist(),
        "sfm_size": list(photos.shape[1:3][::-1]),
        "views": len(images),
    }
    report["synthetic"] = synthetic
    report["depth_source"] = "U-Net"
    if indoor is not None:
        from .indoor import VERSION, indoor_depth

        mono = indoor_depth(photos, indoor, mono.shape[1:])
        report.update(depth_source="Depth Anything V2 Metric Indoor Small", indoor_revision=VERSION)
    cloud = None
    z = mono
    support = np.zeros_like(z, np.uint8)
    if survey is not None:
        # Landmarks stay in camera-0 metres. Only observation pixels are rescaled.
        affine = k @ np.linalg.inv(K)
        survey.pixels = survey.pixels @ affine[:2, :2].T + affine[:2, 2]
        z, support, report["depth"] = dense(images, mono, k, survey)
        cloud = fuse(images, z, probs, support, k, survey.poses, voxel)
        report.update(
            geometry=survey.quality,
            cloud=describe(cloud),
            voxel_m=voxel,
            cameras=[
                {"R": p.R.tolist(), "t": p.t.tolist(), "center": p.center.tolist()}
                for p in survey.poses
            ],
        )
    out.mkdir(exist_ok=True, parents=True)
    if cloud is not None:
        write_ply(out / "room.ply", cloud)
        np.savez_compressed(out / "tracks.npz", world=survey.xyz, uv=survey.pixels)
    output_images(out, images, probs, z)
    np.savez_compressed(
        out / "prediction.npz",
        mono=mono,
        refined=z,
        support=support,
        semantic=probs.argmax(axis=-1).astype(np.uint8),
    )
    write(out / "result.json", report)
    export(out / "index.html", images, photos, probs, z, support, cloud, report)
    return report
