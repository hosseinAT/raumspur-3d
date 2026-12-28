"""Calibrated multiview reconstruction. The outer two frames anchor scale."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


class GeometryError(ValueError):
    """The photos do not constrain a stable 3D solution."""


@dataclass
class Pose:
    """World to camera: x_c = R @ x_w + t."""

    R: np.ndarray
    t: np.ndarray

    @property
    def center(self):
        return -self.R.T @ self.t

    def project(self, world, K):
        cam = world @ self.R.T + self.t
        z = cam[:, 2]
        return (cam @ K.T)[:, :2] / np.maximum(z[:, None], 1e-8), z

    def world(self, cam):
        return (cam - self.t) @ self.R


@dataclass
class Survey:
    poses: list[Pose]
    xyz: np.ndarray
    pixels: np.ndarray  # tracks, views, (x, y). Unobserved coordinates are NaN.
    quality: dict


def detect(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    feats, desc = cv2.SIFT_create(nfeatures=3500, contrastThreshold=0.015).detectAndCompute(
        gray, None
    )
    if desc is None or len(desc) < 25:
        raise GeometryError("Insufficient texture. Include corners and textured surfaces.")
    return np.array([f.pt for f in feats], dtype="d"), desc


def match(a, b, ratio=0.79):
    """Require the ratio test and a consistent reverse nearest neighbour."""
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(a, b, k=2)
    reverse = matcher.match(b, a)
    return {
        p.queryIdx: p.trainIdx
        for p, q in pairs
        if p.distance < ratio * q.distance and reverse[p.trainIdx].trainIdx == p.queryIdx
    }


def triangulate(K, pose, uv0, uv1):
    p0 = K @ np.column_stack((np.eye(3), np.zeros(3)))
    p1 = K @ np.column_stack((pose.R, pose.t))
    h = cv2.triangulatePoints(p0, p1, uv0.T.copy(), uv1.T.copy()).T
    return np.divide(
        h[:, :3], h[:, 3:], out=np.full_like(h[:, :3], np.nan), where=np.abs(h[:, 3:]) > 1e-10
    )


def angles(xyz, center):
    a = xyz / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-12)
    b = xyz - center
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return np.rad2deg(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def errors(poses, xyz, pixels, K):
    output = np.full(pixels.shape[:2], np.nan)
    for j, p in enumerate(poses):
        uv, z = p.project(xyz, K)
        e = np.linalg.norm(uv - pixels[:, j], axis=1)
        output[:, j] = np.where(z > 0, e, np.inf)
    return output


def initialize(features, K, baseline):
    points, descs = zip(*features, strict=True)
    links = match(descs[0], descs[-1])
    if len(links) < 22:
        raise GeometryError("Too few overlapping features in first and last views")
    left = np.array(list(links))
    right = np.array(list(links.values()))
    a, b = points[0][left], points[-1][right]
    E, mask = cv2.findEssentialMat(a, b, K, method=cv2.RANSAC, prob=0.999, threshold=1.15)
    if E is None or E.shape != (3, 3):
        raise GeometryError("No unique essential matrix")
    count, R, t, inliers = cv2.recoverPose(E, a, b, K, mask=mask)
    if count < max(16, 0.25 * len(a)):
        raise GeometryError("Weak overlap or no usable camera translation")
    p0 = Pose(np.eye(3), np.zeros(3))
    last = Pose(R, t.ravel() * baseline)
    # Solve the homogeneous system at unit baseline. Only then change units.
    xyz = baseline * triangulate(K, Pose(R, t.ravel()), a, b)
    uv = np.stack([a, b], axis=1)
    keep = (
        (inliers.ravel() != 0)
        & (errors([p0, last], xyz, uv, K).max(1) < 2.5)
        & (angles(xyz, last.center) > 0.9)
    )
    if keep.sum() < 16 or np.median(angles(xyz[keep], last.center)) < 1.6:
        raise GeometryError("Insufficient parallax. Move the camera sideways instead of panning.")
    xyz = xyz[keep]
    left = left[keep]
    if (
        np.linalg.svd(xyz - xyz.mean(0), compute_uv=False)[-1] / np.sqrt(len(xyz))
        < baseline * 0.018
    ):
        raise GeometryError("All stable features lie on a single plane")
    obs = np.full((len(left), len(points), 2), np.nan)
    obs[:, 0] = a[keep]
    obs[:, -1] = b[keep]
    poses = [p0]
    for j in range(1, len(points) - 1):
        m = match(descs[0], descs[j])
        ix = np.array([i for i, f in enumerate(left) if f in m], dtype=int)
        if len(ix) < 10:
            raise GeometryError(f"Image {j}: too few tracks shared with first and last views")
        q = points[j][[m[left[i]] for i in ix]]
        ok, rv, tv, good = cv2.solvePnPRansac(
            xyz[ix],
            q,
            K,
            None,
            iterationsCount=600,
            reprojectionError=3.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or good is None or len(good) < max(9, 0.4 * len(ix)):
            raise GeometryError(f"Image {j}: camera registration failed")
        g = good.ravel()
        rv, tv = cv2.solvePnPRefineLM(xyz[ix[g]], q[g], K, None, rv, tv)
        obs[ix[g], j] = q[g]
        poses.append(Pose(cv2.Rodrigues(rv)[0], tv.ravel()))
    return Survey(
        poses + [last],
        xyz,
        obs,
        {"pair_matches": len(links), "essential_inliers": int(count), "baseline_m": baseline},
    )


def adjust(survey, K, limit=35):
    """Robust bundle adjustment. First pose fixed, one scale constraint."""
    n = len(survey.poses)
    head = 6 * (n - 1)
    X = np.concatenate(
        [np.r_[cv2.Rodrigues(p.R)[0].ravel(), p.t] for p in survey.poses[1:]] + [survey.xyz.ravel()]
    )
    baseline = survey.quality["baseline_m"]
    slots = [np.flatnonzero(np.isfinite(survey.pixels[:, j, 0])) for j in range(n)]
    sparsity = lil_matrix((2 * sum(map(len, slots)) + 1, len(X)), dtype=int)
    start = 0
    for j, ids in enumerate(slots):
        rows = np.arange(start, start + 2 * len(ids))
        if j:
            sparsity[start : start + len(rows), 6 * (j - 1) : 6 * j] = 1
        for offset in range(3):
            sparsity[rows, head + 3 * np.repeat(ids, 2) + offset] = 1
        start += len(rows)
    sparsity[-1, head - 3 : head] = 1

    def decode(q):
        poses = [survey.poses[0]]
        for k in range(0, head, 6):
            poses.append(Pose(cv2.Rodrigues(q[k : k + 3])[0], q[k + 3 : k + 6]))
        return poses, q[head:].reshape(-1, 3)

    def residual(q):
        poses, pts = decode(q)
        terms = []
        for j, ids in enumerate(slots):
            uv, _ = poses[j].project(pts[ids], K)
            terms.append((uv - survey.pixels[ids, j]).ravel())
        terms.append([1000 * (np.linalg.norm(poses[-1].t) / baseline - 1)])
        return np.concatenate(terms)

    original = residual(X)
    result = least_squares(
        residual,
        X,
        jac_sparsity=sparsity.tocsr(),
        x_scale="jac",
        loss="soft_l1",
        f_scale=0.9,
        max_nfev=limit,
        ftol=1.0e-6,
    )
    poses, xyz = decode(result.x)
    scale = baseline / np.linalg.norm(poses[-1].t)
    poses = [Pose(p.R, p.t * scale) for p in poses]
    survey.quality.update(
        ba_steps=result.nfev,
        ba_converged=bool(result.success),
        initial_rmse_px=float(np.sqrt((original[:-1] ** 2).sum() / sum(map(len, slots)))),
    )
    return Survey(poses, xyz * scale, survey.pixels, survey.quality)


def reconstruct(images, K, baseline, optimize=True):
    if not np.isfinite(baseline) or not 0.03 <= baseline <= 30:
        raise ValueError("Measured baseline must be 0.03..30 m")
    if len(images) < 2:
        raise GeometryError("At least two views required")
    cv2.setRNGSeed(62)
    s = initialize([detect(im) for im in images], K, baseline)
    # Spatially thin duplicate SIFT keypoints and cap CPU/memory consumption.
    _, idx = np.unique(np.floor(s.pixels[:, 0] / 3), axis=0, return_index=True)
    sel = idx[np.linspace(0, len(idx) - 1, min(len(idx), 600), dtype=int)]
    s.xyz = s.xyz[sel]
    s.pixels = s.pixels[sel]
    if optimize:
        s = adjust(s, K)
    err = errors(s.poses, s.xyz, s.pixels, K)
    keep = (np.nanmax(err, axis=1) < 2.5) & (angles(s.xyz, s.poses[-1].center) > 1.0)
    s.xyz = s.xyz[keep]
    s.pixels = s.pixels[keep]
    if len(s.xyz) < 12 or min(np.isfinite(s.pixels[:, :, 0]).sum(0)) < 8:
        raise GeometryError("Too few independent, reprojectable landmarks")
    rms = float(np.sqrt(np.nanmean(err[keep] ** 2)))
    if rms > 1.8:
        raise GeometryError("Unreliable reprojection")
    s.quality.update(
        landmarks=len(s.xyz),
        rmse_px=rms,
        median_angle_deg=float(np.median(angles(s.xyz, s.poses[-1].center))),
        tracks_per_view=np.isfinite(s.pixels[:, :, 0]).sum(0).tolist(),
    )
    return s
