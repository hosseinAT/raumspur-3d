"""Independent real-photo check, using only the endpoint distance as scene scale."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from raumspur.imaging import save_camera
from raumspur.metrics import Scores
from raumspur.pipeline import run
from raumspur.train import digest, write
from raumspur.validation import REDWOOD_SHA


def measure(archive, weights, indoor):
    if digest(archive) != REDWOOD_SHA:
        raise ValueError("Unexpected RGB-D reference archive")
    with TemporaryDirectory() as work, ZipFile(archive) as source:
        root = Path(work)
        folder = root / "rgb"
        folder.mkdir()
        for i in range(5):
            (folder / f"{i:02}.jpg").write_bytes(source.read(f"color/{i:05}.jpg"))
        info = json.loads(source.read("camera_primesense.json"))
        k = np.asarray(info["intrinsic_matrix"]).reshape(3, 3).T
        save_camera(root / "lens.json", k, np.zeros(5), (info["width"], info["height"]))
        lines = source.read("trajectory.log").decode("ascii").splitlines()
        matrices = np.stack([np.loadtxt(lines[t : t + 4]) for t in range(1, len(lines), 5)])
        baseline = float(np.linalg.norm(matrices[-1, :3, 3] - matrices[0, :3, 3]))
        # No depth map or trajectory is passed into reconstruction.
        out = root / "output"
        report = run(folder, root / "lens.json", weights, out, baseline, voxel=0.025, indoor=indoor)
        result = {
            key: report[key]
            for key in ["depth_source", "geometry", "weights_sha256", "depth", "cloud"]
        }
        result.update(archive_sha256=REDWOOD_SHA, views=5, resolution=[320, 240])
        if indoor is not None:
            result["indoor_revision"] = report["indoor_revision"]
        centers = (matrices[:, :3, 3] - matrices[0, :3, 3]) @ matrices[0, :3, :3]
        estimates = np.array([p["center"] for p in report["cameras"]])
        result["center_discrepancy_m"] = np.linalg.norm(centers - estimates, axis=1).tolist()
        targets = []
        for i in range(5):
            raw = np.frombuffer(source.read(f"depth/{i:05}.png"), np.uint8)
            gt = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
            targets.append(cv2.resize(gt, (320, 240), interpolation=cv2.INTER_NEAREST_EXACT))
        with np.load(out / "prediction.npz") as prediction:
            for field in ("mono", "refined"):
                quality = Scores()
                quality.distances(np.asarray(targets) * 0.001, prediction[field])
                result[field] = quality.report()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/roomnet.safetensors"))
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--indoor", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose an unused output path")
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    result = measure(args.archive, args.weights, args.indoor)
    write(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
