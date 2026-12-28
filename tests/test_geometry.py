import numpy as np
import pytest

from raumspur.fusion import pool, write_ply
from raumspur.imaging import frames
from raumspur.sfm import GeometryError, Pose, angles, reconstruct, triangulate
from raumspur.stereo import correspondence, unproject


def test_two_ray_geometry(K):
    a = Pose(np.eye(3), np.zeros(3))
    b = Pose(np.eye(3), np.array([-0.5, 0, 0]))
    world = np.array([[0, 0, 3.0], [0.2, 0.3, 4], [-1, 0.1, 3.0]])
    x, _ = a.project(world, K)
    y, _ = b.project(world, K)
    assert np.allclose(triangulate(K, b, x, y), world)
    assert np.allclose(b.center, [0.5, 0, 0])
    assert (angles(world, b.center) > 1).all()


def test_unproject_axial(K):
    depth = np.full((480, 640), 2.0)
    pts = unproject(depth, K)
    assert np.linalg.norm(pts[0, 0]) > 2
    p = Pose(np.eye(3), np.zeros(3))
    uv, z, visible = correspondence(pts, K, p, depth.shape)
    assert np.allclose(z, depth) and np.allclose(uv[17, 24], [24, 17])
    assert visible[10, 12] and not visible[-1, -1]


@pytest.mark.parametrize("d", [0, 0.01, -1, np.nan, np.inf, 31])
def test_baseline(K, d):
    with pytest.raises(ValueError, match="baseline"):
        reconstruct([], K, d)


def test_no_texture(K):
    with pytest.raises(GeometryError, match="texture"):
        reconstruct(np.zeros((2, 480, 640, 3), np.uint8), K, 0.5)


def test_no_motion(case):
    x, k = frames(case / "photos", case / "camera.json")
    with pytest.raises(GeometryError):
        reconstruct(x[[0, 0]], k, 0.40)


def test_registration(case):
    x, k = frames(case / "photos", case / "camera.json")
    s = reconstruct(x, k, 1.6)
    assert len(s.xyz) > 50 and np.all(s.xyz[:, 2] > 0)
    assert len(s.poses) == 5
    assert np.linalg.norm(s.poses[-1].center) == pytest.approx(1.6)
    assert s.quality["rmse_px"] < s.quality["initial_rmse_px"]
    with np.load(case / "reference.npz") as gt:
        target = (gt["centers"] - gt["centers"][0]) @ gt["orient"][0]
    assert np.max(np.linalg.norm(np.stack([p.center for p in s.poses]) - target, axis=1)) < 0.055


def test_scale_gauge(case):
    x, k = frames(case / "photos", case / "camera.json")
    a = reconstruct(x[[0, 4]], k, 1.6, False)
    b = reconstruct(x[[0, 4]], k, 0.8, False)
    assert np.allclose(a.xyz, 2 * b.xyz)


def test_voxel_vote_and_ply(tmp_path):
    xyz = np.array([[0.01, 0, 0], [0.025, 0, 0], [0.012, 0, 0], [-0.015, 0, 0]])
    colors = np.full((4, 3), 130)
    proba = np.eye(6)[[1, 1, 2, 0]]
    out = pool(xyz, colors, proba, np.array([0, 1, 1, 2]), np.array([1.0, 1.0, 3.0, 1.0]), 0.05)
    assert out.labels.tolist() == [0, 2]
    assert out.views.tolist() == [1, 2]
    assert out.score[1] == pytest.approx(0.6)
    path = tmp_path / "room.ply"
    write_ply(path, out)
    header, data = path.read_bytes().split(b"end_header\n", 1)
    assert b"element vertex 2" in header and len(data) == 2 * 21


@pytest.mark.parametrize("size", [0.0, -1.0, 1.0, 0.04])
def test_empty_pool(size):
    with pytest.raises(ValueError):
        pool([], [], [], [], [], size)
