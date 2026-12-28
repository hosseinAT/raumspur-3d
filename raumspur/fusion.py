"""Fuse consistent semantic measurements in the coordinate system of view 0."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import LABELS
from .stereo import unproject


@dataclass
class Cloud:
    xyz: np.ndarray
    rgb: np.ndarray
    labels: np.ndarray
    score: np.ndarray
    views: np.ndarray


def pool(points, colors, probabilities, ids, weight, voxel):
    if not 0.005 <= voxel <= 0.35:
        raise ValueError("voxel must be 5..350 mm")
    if len(points) == 0:
        raise ValueError("No consistent surface samples")
    vox = np.floor(points / voxel).astype(np.int64)
    _, indices = np.unique(vox, axis=0, return_inverse=True)
    indices = indices.ravel()
    total = np.bincount(indices, weights=weight)

    def mean(values):
        return np.stack(
            [np.bincount(indices, weights=column * weight) / total for column in values.T], axis=-1
        )

    votes = mean(probabilities)
    unique = np.unique(np.column_stack([indices, ids]), axis=0)
    views = np.bincount(unique[:, 0], minlength=len(total))
    return Cloud(
        mean(points).astype("f"),
        mean(colors).round().clip(0, 255).astype("uint8"),
        votes.argmax(axis=1).astype("uint8"),
        votes.max(axis=1).astype("f"),
        views.astype("uint8"),
    )


def fuse(images, depth, probs, support, K, poses, voxel=0.04):
    rows = []
    for i, pose in enumerate(poses):
        xyz = pose.world(unproject(depth[i], K))
        mask = (support[i] >= 1) & (depth[i] > 0.12) & (depth[i] < 30)
        mask[:2] = False
        mask[-2:] = False
        mask[:, :2] = False
        mask[:, -2:] = False
        # Reject the transition band around a discontinuity in axial depth.
        gy, gx = np.gradient(np.log(depth[i]))
        mask &= np.hypot(gx, gy) < 0.11
        prob = probs[i][mask]
        w = (1 + support[i][mask]) * prob.max(axis=1)
        rows.append((xyz[mask], images[i][mask], prob, np.full(len(w), i), w))
    return pool(*(np.concatenate(column) for column in zip(*rows, strict=True)), voxel=voxel)


def write_ply(path, cloud):
    """Binary little-endian PLY. All class IDs are zero-based."""
    n = len(cloud.xyz)
    dtype = [
        ("xyz", "<f4", 3),
        ("rgb", "u1", 3),
        ("class_id", "u1"),
        ("score", "<f4"),
        ("views", "u1"),
    ]
    table = np.empty(n, dtype=dtype)
    for name, data in zip(
        table.dtype.names,
        (cloud.xyz, cloud.rgb, cloud.labels, cloud.score, cloud.views),
        strict=True,
    ):
        table[name] = data
    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment unit metre",
        "comment camera 0 x right y down z forward",
        f"element vertex {n}",
    ]
    for typ, fields in (
        ("float", "x y z"),
        ("uchar", "red green blue class_id"),
        ("float", "score"),
        ("uchar", "views"),
    ):
        header.extend(f"property {typ} {x}" for x in fields.split())
    with Path(path).open("wb") as stream:
        stream.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
        table.tofile(stream)


def describe(cloud):
    return dict(
        points=len(cloud.xyz),
        multi_view_voxels=int((cloud.views > 1).sum()),
        by_label={name: int((cloud.labels == i).sum()) for i, name in enumerate(LABELS)},
    )
