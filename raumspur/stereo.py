"""Photometric plane sweep regularised by the independent monocular estimate."""

import cv2
import numpy as np


def sweep_one(gray, K, poses, j, depth, planes=64):
    """Warp neighbours onto fronto-parallel planes. Depth is axial Z, not range."""
    ref = gray[j]
    h, w = ref.shape
    origin = poses[j]

    def average(x):
        return cv2.boxFilter(x, -1, (7, 7), normalize=True)

    mean = average(ref)
    var = (average(ref * ref) - mean * mean).clip(0)
    # Choose the closest camera on either side in the acquisition order.
    peers = [a for a in (j - 1, j + 1) if 0 <= a < len(poses)]
    transforms = []
    for k in peers:
        R = poses[k].R @ origin.R.T
        t = poses[k].t - R @ origin.t
        transforms.append((gray[k], R, t))
    near, far = np.quantile(depth, [0.015, 0.985]) * [0.65, 1.30]
    hypotheses = 1 / np.linspace(1 / near, 1 / far, planes)
    inv = np.linalg.inv(K)
    best = np.full_like(ref, np.inf)
    pick = depth.copy()
    confidence = np.zeros_like(ref)
    for z in hypotheses:
        score = np.zeros_like(ref)
        votes = np.zeros_like(ref)
        for img, R, t in transforms:
            # H maps a pixel in the reference image to a pixel in the other camera.
            A = R.copy()
            A[:, 2] += t / z
            warped = cv2.warpPerspective(
                img,
                K @ A @ inv,
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderValue=-512,
            )
            m = average(warped)
            vv = (average(warped * warped) - m * m).clip(0)
            corr = (average(ref * warped) - mean * m) / np.sqrt((var + 3) * (vv + 3))
            valid = (cv2.erode(warped, np.ones((7, 7), np.uint8)) >= 0) & (vv > 5)
            score += valid * corr.clip(-1, 1)
            votes += valid
        score /= np.maximum(votes, 1)
        cost = 1 - score + 0.42 * np.abs(np.log(depth / z))
        ok = (cost < best) & (var > 6) & (votes > 0)
        best[ok] = cost[ok]
        pick[ok] = z
        confidence[ok] = score[ok]
    return np.where(confidence > 0.66, pick, depth).astype("f"), confidence


def lattice(shape):
    v, u = np.indices(shape, dtype=np.float32)
    return np.stack((u, v, np.ones_like(u)), axis=-1)


def unproject(depth, K):
    return lattice(depth.shape) @ np.linalg.inv(K).T * depth[..., None]


def correspondence(world, K, pose, shape):
    h, w = shape
    uv, z = pose.project(world.reshape(-1, 3), K)
    u, v = uv.T
    valid = (z > 0) & (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1)
    return uv.reshape(h, w, 2).astype("f"), z.reshape(h, w), valid.reshape(h, w)


def dense(images, mono, K, survey):
    """Scale each proposal from tracks, refine textured areas, reject occlusions."""
    gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype("f") for x in images]
    corrected = []
    scales = []
    for j, p in enumerate(survey.poses):
        _, expected = p.project(survey.xyz, K)
        uv = survey.pixels[:, j]
        sel = np.isfinite(uv[:, 0])
        x, y = np.rint(uv[sel]).astype(int).T
        x = x.clip(0, mono.shape[2] - 1)
        y = y.clip(0, mono.shape[1] - 1)
        scale = float(np.median(expected[sel] / mono[j, y, x]))
        if not 0.1 < scale < 10:
            raise ValueError("Check baseline units or calibration")
        corrected.append(mono[j] * scale)
        scales.append(scale)
    proposals, photometric = zip(
        *(sweep_one(gray, K, survey.poses, i, z) for i, z in enumerate(corrected)), strict=True
    )
    refined = []
    support = []
    for j, pose in enumerate(survey.poses):
        world = pose.world(unproject(proposals[j], K))
        agreement = np.zeros(mono[j].shape, dtype="uint8")
        for k, other in enumerate(survey.poses):
            if k == j:
                continue
            uv, z, visible = correspondence(world, K, other, mono[j].shape)
            estimate = cv2.remap(proposals[k], uv, None, cv2.INTER_LINEAR)
            agreement += (visible & (np.abs(z - estimate) < 0.075 * z)).astype("uint8")
        trust = np.where((agreement > 0) & (photometric[j] > 0.66), 0.9, 0)
        mixed = trust * proposals[j] + (1 - trust) * corrected[j]
        refined.append(mixed.astype("f"))
        support.append(agreement)
    return (
        np.stack(refined),
        np.stack(support),
        dict(
            scales=scales,
            photometric_fraction=float((np.stack(photometric) > 0.66).mean()),
            supported_fraction=float((np.stack(support) > 0).mean()),
        ),
    )
