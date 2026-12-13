import numpy as np
import pytest
from pyannote.core import Annotation, Segment, Timeline

from pyannote.metrics.spotting import LowLatencySpeakerSpotting


@pytest.mark.parametrize("as_annotation", [False, True])
def test_fixed_latency_spotting_scores_speech_and_wall_time(as_annotation):
    metric = LowLatencySpeakerSpotting(latencies=[1.5])
    reference = Annotation()
    reference[Segment(0, 1)] = "speaker"
    reference[Segment(2, 3)] = "speaker"
    if not as_annotation:
        reference = reference.get_timeline()

    # After a one-second gap, 1.5 seconds of speech corresponds to 2.5s.
    metric(reference, [(0.5, 0.2), (2.1, 0.9), (2.8, 1.0)])
    metric(Timeline(), [(0.5, 0.4)])

    curves = metric.det_curve()
    speaker_thresholds = curves["speaker"][1.5][0]
    absolute_thresholds = curves["absolute"][1.5][0]
    np.testing.assert_allclose(speaker_thresholds[:2], [0.4, 0.9])
    np.testing.assert_allclose(absolute_thresholds[:2], [0.2, 0.4])


def test_variable_latency_spotting_keeps_time_to_threshold():
    metric = LowLatencySpeakerSpotting(thresholds=[0.5])
    reference = Timeline([Segment(0, 1), Segment(2, 3)])
    metric(reference, [(0.5, 0.2), (2.1, 0.9)])
    np.testing.assert_allclose(metric.speaker_latency, [1.1])
    np.testing.assert_allclose(metric.absolute_latency, [2.1])
