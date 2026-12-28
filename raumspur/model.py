"""A compact shared U-Net with a categorical and a log-depth head."""

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from . import LABELS


def block(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )


class RoomNet(nn.Module):
    """Input is one RGB image plus two deterministic pinhole ray coordinates."""

    def __init__(self):
        super().__init__()
        self.stem = block(5, 12)
        self.enc1 = block(12, 24)
        self.enc2 = block(24, 48)
        self.center = block(48, 80)
        self.dec2 = block(128, 48)
        self.dec1 = block(72, 24)
        self.dec0 = block(36, 16)
        self.category = nn.Conv2d(16, len(LABELS), 1)
        self.depth = nn.Sequential(nn.Conv2d(16, 12, 3, padding=1), nn.ReLU(), nn.Conv2d(12, 1, 1))

    @staticmethod
    def merge(coarse, fine):
        return torch.cat(
            [
                F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False),
                fine,
            ],
            dim=1,
        )

    def forward(self, x):
        a = self.stem(x)
        b = self.enc1(F.max_pool2d(a, 2))
        c = self.enc2(F.max_pool2d(b, 2))
        t = self.center(F.max_pool2d(c, 2))
        y = self.dec2(self.merge(t, c))
        y = self.dec1(self.merge(y, b))
        y = self.dec0(self.merge(y, a))
        return self.category(y), self.depth(y)[:, 0] + 1.1


def features(images, K):
    n, h, w, _ = images.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    k = K[:, :, :, None, None]
    out = np.empty((n, h, w, 5), dtype="f")
    out[:, :, :, :3] = (images.astype("f") - 128) / 100
    out[:, :, :, 3] = (xx - k[:, 0, 2]) / k[:, 0, 0]
    out[:, :, :, 4] = (yy - k[:, 1, 2]) / k[:, 1, 1]
    return torch.from_numpy(out).permute(0, 3, 1, 2)


def load_model(path):
    model = RoomNet()
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(net, batch):
    logits, logz = net(batch)
    return logits.softmax(dim=1).numpy(), logz.clamp(-2.5, 3.4).exp().numpy()
