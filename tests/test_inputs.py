import cv2
import numpy as np
import pytest
from PIL import Image

from raumspur.dataset import SPLITS, check
from raumspur.imaging import (
    calibrate,
    files,
    frames,
    load_camera,
    rgb,
    save_camera,
    scale_camera,
    validate,
)
from raumspur.indoor import verify
from raumspur.render import sequence
from raumspur.validation import redwood


def test_sensor_resize(K):
    small = scale_camera(K, (640, 480), (320, 240))
    assert np.allclose(small[:2, 2], [159.5, 119.5])
    assert np.allclose(scale_camera(small, (320, 240), (640, 480)), K)


def test_round_trip_camera(K, tmp_path):
    p = tmp_path / "lens.json"
    save_camera(p, K, np.zeros(5), (640, 480))
    k, d, size = load_camera(p)
    assert np.array_equal(K, k) and not d.any() and size == (640, 480)


@pytest.mark.parametrize(
    ("i", "j", "v"), [(0, 1, 1), (1, 0, -1), (0, 0, 0), (0, 2, 844), (2, 2, 2), (1, 1, np.inf)]
)
def test_bad_camera(K, i, j, v):
    K[i, j] = v
    with pytest.raises(ValueError):
        validate(K, np.zeros(5), (640, 480))


def test_wrong_coefficients(K):
    with pytest.raises(ValueError):
        validate(K, np.zeros(3), (640, 480))


def test_mixed_resolution(tmp_path, K):
    folder = tmp_path / "photos"
    folder.mkdir()
    save_camera(tmp_path / "k.json", K, np.zeros(5), (640, 480))
    Image.new("RGB", (640, 480)).save(folder / "01.png")
    Image.new("RGB", (600, 480)).save(folder / "02.png")
    with pytest.raises(ValueError, match="calibrated"):
        frames(folder, tmp_path / "k.json")


def test_empty(tmp_path):
    with pytest.raises(ValueError):
        files(tmp_path)
    with pytest.raises(ValueError):
        files(tmp_path / "absent")


def test_order_and_limits(tmp_path):
    for name in ["11.png", "01.png", "z.jpg", "notes.md"]:
        (tmp_path / name).touch()
    assert [p.name for p in files(tmp_path)] == ["01.png", "11.png", "z.jpg"]
    with pytest.raises(ValueError):
        files(tmp_path, 2)


def test_orientation_guard(tmp_path):
    im = Image.new("RGB", (96, 128))
    ex = im.getexif()
    ex[274] = 6
    im.save(tmp_path / "bad.jpg", exif=ex)
    with pytest.raises(ValueError, match="EXIF"):
        rgb(tmp_path / "bad.jpg")


@pytest.mark.parametrize("field,value", [(1, 19), (2, -1), (1, 255), (2, 0), (3, np.nan)])
def test_bad_training_pair(rgbd, field, value):
    rgbd[field].fill(value)
    with pytest.raises(ValueError):
        check(*rgbd)


def test_split_by_room():
    used = set()
    for start, n in SPLITS.values():
        sequence_ids = set(range(start, start + n))
        assert not used.intersection(sequence_ids)
        used.update(sequence_ids)


def test_render_repeats_and_perturbs():
    a = next(sequence(127))
    b = next(sequence(127))
    c = next(sequence(127, shift=True))
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x, y)
    assert not np.array_equal(a[0], c[0])
    assert np.array_equal(a[1], c[1]) and (a[2] > 0).all()


def test_archive_rejected_before_decode(tmp_path):
    p = tmp_path / "bad.zip"
    p.write_bytes(b"bad")
    with pytest.raises(ValueError, match="archive"):
        redwood(p, None)
    with pytest.raises(ValueError, match="model"):
        p.rename(tmp_path / "model.safetensors")
        verify(tmp_path)


def test_board_failure(tmp_path):
    Image.new("RGB", (240, 180)).save(tmp_path / "white.png")
    with pytest.raises(ValueError, match="seven"):
        calibrate(tmp_path, 8, 6, 25, tmp_path / "out.json")


def test_recover_calibration(tmp_path, K):
    # A perspective-warped, planar black and white board. Known 500 px focal length.
    chess = np.indices((7, 10)).sum(axis=0) % 2
    chess = np.kron(chess, np.ones((60, 60), np.uint8)).astype(np.uint8) * 255
    corners = np.float32([[0, 0, 0], [0.30, 0, 0], [0.30, 0.21, 0], [0, 0.21, 0]])
    rng = np.random.default_rng(42)
    for i in range(12):
        r = rng.uniform(-0.42, 0.42, 3)
        t = np.array(
            [
                -0.15 + rng.uniform(-0.045, 0.045),
                -0.11 + rng.uniform(-0.05, 0.05),
                rng.uniform(0.54, 0.78),
            ]
        )
        pts = cv2.projectPoints(corners, r, t, K, None)[0].reshape(-1, 2)
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [600, 0], [600, 420], [0, 420]]), pts)
        im = cv2.warpPerspective(chess, H, (640, 480), borderValue=165)
        cv2.imwrite(str(tmp_path / f"board{i:02}.png"), im)
    out = tmp_path / "calibration.json"
    result = calibrate(tmp_path, 9, 6, 30, out)
    k, _, _ = load_camera(out)
    assert result["rms_px"] < 0.65
    assert abs(k[0, 0] - 500) < 20 and abs(k[1, 1] - 500) < 20
