import numpy as np

from pyannote.metrics.binary_classification import det_curve


def test_det_curve_distance_scores_as_list():
    labels = [False, False, True, True]
    scores = [0.9, 0.8, 0.2, 0.1]
    expected = det_curve(labels, np.asarray(scores), distances=True)
    actual = det_curve(labels, scores, distances=True)
    for result, reference in zip(actual, expected):
        np.testing.assert_allclose(result, reference)
