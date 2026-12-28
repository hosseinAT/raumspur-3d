import numpy as np
import pytest

from raumspur.metrics import Scores


def test_manual_confusion():
    s = Scores()
    s.labels([0, 1, 1, 0, 255], [0, 1, 0, 0, 5])
    m = s.report()
    assert m["iou"]["Wand"] == pytest.approx(2 / 3)
    assert m["iou"]["Boden"] == pytest.approx(1 / 2)
    assert m["iou"]["Tür"] is None
    assert m["miou"] == pytest.approx(7 / 12)
    assert m["label_pixels"] == 4


def test_spurious_prediction_counts_as_zero_iou():
    s = Scores()
    s.labels([0, 0], [0, 4])
    assert s.report()["miou"] == 0.25


def test_depth_units_and_missing_gt():
    s = Scores()
    s.distances([1, 2, np.nan, 0, -1], [2, 1, 0, 0, -2])
    assert s.report() == {"depth_pixels": 2, "ignored_depth": 3, "rmse_m": 1.0, "abs_rel": 0.75}


def test_pooling_counts_pixels():
    s = Scores()
    s.distances([1], [2])
    s.distances([2, 2, 2], [2, 2, 2])
    assert s.report()["abs_rel"] == 0.25
    assert s.report()["rmse_m"] == 0.5


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_bad_estimate_at_valid_reference(value):
    with pytest.raises(ValueError):
        Scores().distances([1], [value])


@pytest.mark.parametrize("a,b", [([7], [1]), ([0], [-1]), ([1.0], [1]), ([0, 1], [0]), ([-1], [0])])
def test_invalid_class_arrays(a, b):
    with pytest.raises(ValueError):
        Scores().labels(a, b)


def test_depth_requires_same_shape():
    with pytest.raises(ValueError):
        Scores().distances([1], [1, 2])


def test_no_valid_samples():
    s = Scores()
    s.distances([0], [1])
    with pytest.raises(ValueError):
        s.report()
