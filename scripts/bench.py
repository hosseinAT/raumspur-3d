"""Reproduce the published tables, never use references to reconstruct."""

import argparse
from pathlib import Path

import cv2
import torch

from raumspur.dataset import capture
from raumspur.pipeline import run
from raumspur.train import evaluate, write
from raumspur.validation import redwood, survey_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/roomnet.safetensors"))
    parser.add_argument("--data", type=Path, default=Path("runtime/data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    p = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    p.out.mkdir(parents=True, exist_ok=False)
    val = evaluate(p.data, p.weights)
    write(p.out / "scores.json", val)
    for name, q in val["splits"].items():
        print(name, q["miou"], q["abs_rel"], q["rmse_m"], flush=True)
    if p.archive:
        real = redwood(p.archive, p.weights)
        write(p.out / "redwood.json", real)
        print("Redwood", real["raw"], flush=True)
    results = []
    for seed in [707, 708, 709, 710, 711, 712]:
        base = p.out / str(seed)
        capture(base, seed)
        try:
            report = run(
                base / "photos",
                base / "camera.json",
                p.weights,
                base / "result",
                1.6,
                synthetic=True,
            )
            metrics = survey_metrics(base / "result", base / "reference.npz")
            results.append(
                dict(seed=seed, geometry=report["geometry"], cloud=report["cloud"], quality=metrics)
            )
            print(
                seed,
                report["geometry"]["rmse_px"],
                metrics["mono"]["rmse_m"],
                metrics["refined"]["rmse_m"],
                flush=True,
            )
        except ValueError as exc:
            results.append({"seed": seed, "rejected": str(exc)})
            print("Rejected", seed, exc, flush=True)
        write(p.out / "surveys.json", results)


if __name__ == "__main__":
    main()
