import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from raumspur.__main__ import DEFAULT, main
from raumspur.imaging import save_camera
from raumspur.importer import convert
from raumspur.model import RoomNet, features
from raumspur.pipeline import run
from raumspur.render import camera, sequence
from raumspur.train import assess, digest, load_model, loss, read_split, train
from raumspur.validation import survey_metrics


@pytest.fixture
def imports(tmp_path):
    root = tmp_path / "capture"
    for i, split in enumerate(("train", "val", "test")):
        folder = root / split / f"room{i}"
        for sub in ("rgb", "classes", "depth_mm"):
            (folder / sub).mkdir(exist_ok=True, parents=True)
        save_camera(folder / "camera.json", camera(128, 96, 98), np.zeros(5), (128, 96))
        rgb, labels, z, *_ = next(sequence(880 + i))
        Image.fromarray(rgb).save(folder / "rgb/frame.jpg")
        Image.fromarray(labels).save(folder / "classes/frame.png")
        cv2.imwrite(str(folder / "depth_mm/frame.png"), (z * 1000).astype("uint16"))
    return root


def test_train_one_epoch(imports, tmp_path):
    out = tmp_path / "local"
    assert convert(imports, out) == {"train": 1, "val": 1, "test": 1}
    weights = train(out, tmp_path / "learn", epochs=1, batch=1)
    report = assess(load_model(weights), read_split(out, "test"))
    assert 0 <= report["miou"] <= 1 and report["rmse_m"] > 0
    assert (tmp_path / "learn/history.json").exists()


@pytest.mark.parametrize("failure", ["group", "image", "no-depth", "label", "shape"])
def test_split_failures(imports, tmp_path, failure):
    root = imports / "test/room2"
    if failure == "group":
        root.rename(root.parent / "room0")
    elif failure == "image":
        shutil.copyfile(imports / "val/room1/rgb/frame.jpg", root / "rgb/frame.jpg")
    elif failure == "no-depth":
        (root / "depth_mm/frame.png").unlink()
    elif failure == "label":
        Image.new("L", (128, 96), 7).save(root / "classes/frame.png")
    elif failure == "shape":
        Image.new("L", (130, 96), 5).save(root / "classes/frame.png")
    with pytest.raises(ValueError):
        convert(imports, tmp_path / "data")
    assert not (tmp_path / "data").exists()


def test_model_gradient_for_sparse_depth(rgbd):
    x, y, z, k = rgbd
    y[:, :8] = 255
    z[:, ::2] = 0
    f = features(x, k)
    pred, logd = RoomNet()(f)
    assert pred.shape == (1, 6, 96, 128)
    value = loss(pred, logd, torch.tensor(y).long(), torch.tensor(z))
    assert torch.isfinite(value)
    value.backward()


def test_frozen_model_record():
    summary = json.loads(Path("benchmarks/synthetic.json").read_text())
    assert digest(DEFAULT) == summary["weights_sha256"]
    assert summary["splits"]["test"]["frames"] == 96
    assert summary["splits"]["shift"]["miou"] > 0.75
    x, y, z, k = map(np.stack, zip(*(sample[:4] for sample in sequence(520)), strict=True))
    stats = assess(load_model(DEFAULT), (x, y, z, k))
    assert stats["miou"] > 0.80
    assert stats["abs_rel"] < 0.26


def test_baseline_required(case, tmp_path):
    with pytest.raises(ValueError, match="distance"):
        run(case / "photos", case / "camera.json", DEFAULT, tmp_path / "target")


def test_output_refuses_overwrite(case, tmp_path):
    (tmp_path / "old").write_text("unchanged")
    with pytest.raises(ValueError, match="empty"):
        run(case / "photos", case / "camera.json", DEFAULT, tmp_path, 1.6)
    assert (tmp_path / "old").read_text() == "unchanged"


def test_single(case, tmp_path):
    folder = tmp_path / "one"
    folder.mkdir()
    shutil.copyfile(case / "photos/frame-02.png", folder / "one.png")
    with pytest.raises(ValueError, match="single"):
        run(folder, case / "camera.json", DEFAULT, tmp_path / "bad", 1.6)
    out = tmp_path / "good"
    s = run(folder, case / "camera.json", DEFAULT, out)
    assert s["mode"] == "monocular" and "cameras" not in s
    assert not (out / "room.ply").exists()
    assert cv2.imread(str(out / "00_depth_mm.png"), -1).dtype == np.uint16


@pytest.mark.integration
def test_complete_survey(case, tmp_path):
    out = tmp_path / "result"
    s = run(case / "photos", case / "camera.json", DEFAULT, out, 1.6)
    quality = survey_metrics(out, case / "reference.npz")
    assert s["cloud"]["points"] > 5000 and len(s["cameras"]) == 5
    assert quality["refined"]["rmse_m"] < 0.55 and quality["semantic"]["miou"] > 0.75
    assert quality["camera_center_rmse_m"] < 0.1
    assert (out / "room.ply").stat().st_size > 100_000
    assert "data:image/jpeg;base64" in (out / "index.html").read_text()
    assert not (out / "reference.npz").exists()


def test_cli_refuses_existing_path(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["demo", "--out", str(tmp_path)])
    assert exc.value.code == 2
