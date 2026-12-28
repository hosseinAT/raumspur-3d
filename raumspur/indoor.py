"""Optional metric monocular depth prior for real photographs."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .train import digest

REPO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
VERSION = "8078d68a9c75a972131914f6afd0c1723be0da7f"
CHECKSUMS = {
    "model.safetensors": "e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3",
    "config.json": "0b1d9fc591693d16b864249a9cfcf5264c8c00be999c1643fa1c64dc105d55f8",
    "preprocessor_config.json": "533b16a60445d7cab5086d39b45f92be45624b977972c62d5984d93e98366063",
}


def verify(path):
    for filename, sha in CHECKSUMS.items():
        if digest(Path(path) / filename) != sha:
            raise ValueError("Unexpected model file: " + filename)


@torch.inference_mode()
def indoor_depth(images, path, output):
    """No implicit download. Use the explicitly installed local safetensors."""
    verify(path)
    from transformers import DepthAnythingForDepthEstimation, DPTImageProcessor

    net = DepthAnythingForDepthEstimation.from_pretrained(
        path, local_files_only=True, use_safetensors=True
    ).eval()
    proc = DPTImageProcessor.from_pretrained(path, local_files_only=True)
    results = []
    for rgb in images:
        x = proc(images=Image.fromarray(rgb), return_tensors="pt")
        z = net(**x).predicted_depth
        v = torch.nn.functional.interpolate(
            z[:, None], size=output, mode="bicubic", align_corners=False
        )[0, 0]
        if not torch.isfinite(v).all():
            raise ValueError("Non-finite depth prior")
        results.append(v.clamp(0.05, 20).numpy())
    return np.stack(results)
