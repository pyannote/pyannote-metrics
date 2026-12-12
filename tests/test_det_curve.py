import numpy as np
import pytest

from pyannote.metrics.binary_classification import det_curve


@pytest.mark.parametrize("distances", [False, True])
def test_perfect_separation_has_zero_eer(distances):
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    if distances:
        scores = 1 - scores
    _, _, _, eer = det_curve([False, False, True, True], scores, distances=distances)
    assert eer == 0.0


def test_eer_at_observed_operating_point():
    _, _, _, eer = det_curve([True, False, True, False], [0.9, 0.8, 0.2, 0.1])
    assert eer == 0.5


def test_eer_between_operating_points():
    # The tied scores move (FPR, FNR) from (0, 1/2) to (2/3, 0).
    _, _, _, eer = det_curve(
        [True, False, False, True, False], [0.9, 0.5, 0.5, 0.5, 0.1]
    )
    assert eer == pytest.approx(2 / 7)
