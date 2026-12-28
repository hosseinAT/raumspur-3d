import cv2
import numpy as np
import pytest
import torch

from raumspur.dataset import capture
from raumspur.render import camera

torch.set_num_threads(2)
cv2.setNumThreads(2)


@pytest.fixture
def K():
    return camera(640, 480, 500.0)


@pytest.fixture(scope="session")
def case(tmp_path_factory):
    path = tmp_path_factory.mktemp("survey")
    capture(path)
    return path


@pytest.fixture
def rgbd(K):
    x = np.zeros((1, 96, 128, 3), np.uint8)
    y = np.zeros((1, 96, 128), np.uint8)
    z = np.ones_like(y, dtype=np.float32)
    return x, y, z, K[None].copy()
