"""Local command line entry points for a complete indoor survey."""

import json
from argparse import ArgumentParser
from pathlib import Path

import cv2
import torch

DEFAULT = Path("weights/roomnet.safetensors")


def make_parser():
    p = ArgumentParser(
        prog="raumspur", description="Calibrate, reconstruct or evaluate indoor RGB images."
    )
    subs = p.add_subparsers(dest="action", required=True)
    for name in ("demo", "scan", "calibrate", "generate", "train", "evaluate", "redwood"):
        sub = subs.add_parser(name)
        if name in ("demo", "scan", "evaluate", "redwood"):
            sub.add_argument("--weights", type=Path, default=DEFAULT)
        if name in ("scan", "redwood"):
            sub.add_argument("--indoor", type=Path, help="Local verified Depth Anything directory")
        if name in ("demo", "scan", "calibrate", "train", "evaluate", "redwood"):
            sub.add_argument("--out", type=Path, required=True)
        if name in ("generate", "train", "evaluate"):
            sub.add_argument("--data", type=Path, default=Path("runtime/data"))
        if name in ("calibrate", "scan"):
            sub.add_argument("--images", type=Path, required=True)
        if name == "calibrate":
            sub.add_argument("--cols", type=int, required=True, help="Number of inner corners")
            sub.add_argument("--rows", type=int, required=True)
            sub.add_argument("--square-mm", type=float, required=True)
        if name == "scan":
            sub.add_argument("--camera", required=True, type=Path)
            sub.add_argument(
                "--baseline-m", type=float, help="Separation of first and last optical centres"
            )
            sub.add_argument("--voxel-m", type=float, default=0.04)
            sub.add_argument("--no-ba", action="store_true")
        if name == "demo":
            sub.add_argument("--seed", type=int, default=707)
        if name == "train":
            sub.add_argument("--epochs", type=int, default=18)
            sub.add_argument(
                "--basic", action="store_true", help="Disable extra photometric augmentation"
            )
        if name == "evaluate":
            sub.add_argument(
                "--splits", choices=["test", "shift", "val"], nargs="+", default=["test", "shift"]
            )
        if name == "redwood":
            sub.add_argument("--archive", required=True, type=Path)
    imp = subs.add_parser("import-rgbd", help="Prepare a room-disjoint dataset")
    imp.add_argument("--source", type=Path, required=True)
    imp.add_argument("--out", type=Path, required=True)
    return p


def execute(a):
    from .dataset import capture, create
    from .imaging import calibrate
    from .pipeline import run
    from .train import evaluate, train, write
    from .validation import redwood, survey_metrics

    if a.action == "import-rgbd":
        from .importer import convert

        return convert(a.source, a.out)
    if a.action == "generate":
        if a.data.exists() and any(a.data.iterdir()):
            raise ValueError("Choose an empty data directory")
        create(a.data)
        return {"data": str(a.data)}
    if a.out.exists():
        raise ValueError("Output already exists. Choose a new name.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.action == "demo":
        capture(a.out, a.seed)
        report = run(
            a.out / "photos",
            a.out / "camera.json",
            a.weights,
            a.out / "result",
            1.6,
            synthetic=True,
        )
        quality = survey_metrics(a.out / "result", a.out / "reference.npz")
        write(a.out / "evaluation.json", quality)
        return {
            "viewer": str(a.out / "result/index.html"),
            "geometry": report["geometry"],
            "validation": quality,
        }
    if a.action == "scan":
        return run(
            a.images, a.camera, a.weights, a.out, a.baseline_m, a.voxel_m, not a.no_ba, a.indoor
        )
    if a.action == "calibrate":
        return calibrate(a.images, a.cols, a.rows, a.square_mm, a.out)
    if a.action == "train":
        return {"model": str(train(a.data, a.out, a.epochs, robust=not a.basic))}
    report = (
        redwood(a.archive, a.weights, a.indoor)
        if a.action == "redwood"
        else evaluate(a.data, a.weights, a.splits)
    )
    write(a.out, report)
    return report


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    try:
        print(json.dumps(execute(args), ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
