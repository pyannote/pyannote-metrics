import pytest
from pyannote.core import Annotation, Segment, Timeline

from pyannote.metrics.diarization import DiarizationCompleteness


def test_skip_reference_overlap_even_if_hypothesis_does_not_overlap():
    reference = Annotation()
    reference[Segment(0, 3)] = "a"
    reference[Segment(1, 2)] = "b"

    hypothesis = Annotation()
    hypothesis[Segment(0, 1)] = "x"
    hypothesis[Segment(1, 2)] = "y"
    hypothesis[Segment(2, 3)] = "x"

    uem = Timeline([Segment(0, 3)])
    assert DiarizationCompleteness()(reference, hypothesis, uem=uem) < 1.0
    score = DiarizationCompleteness(skip_overlap=True)(reference, hypothesis, uem=uem)
    assert score == pytest.approx(1.0)


def test_do_not_skip_overlap_that_exists_only_in_hypothesis():
    reference = Annotation()
    reference[Segment(0, 3)] = "a"
    hypothesis = Annotation()
    hypothesis[Segment(0, 3)] = "x"
    hypothesis[Segment(1, 2)] = "y"

    uem = Timeline([Segment(0, 3)])
    assert DiarizationCompleteness()(reference, hypothesis, uem=uem) == pytest.approx(
        0.0
    )
    score = DiarizationCompleteness(skip_overlap=True)(reference, hypothesis, uem=uem)
    assert score == pytest.approx(0.0)


def test_collar_matches_explicit_exclusion_around_reference_boundaries():
    reference = Annotation()
    reference[Segment(0, 2)] = "a"
    reference[Segment(2, 4)] = "b"
    hypothesis = Annotation()
    hypothesis[Segment(0, 3)] = "x"
    hypothesis[Segment(3, 4)] = "y"

    # A 0.4-second collar removes 0.2 seconds on either side of each
    # reference boundary, not around the hypothesis boundary at 3.0.
    uem = Timeline([Segment(0, 4)])
    reference_collar_uem = Timeline([Segment(0.2, 1.8), Segment(2.2, 3.8)])
    expected = DiarizationCompleteness()(
        reference, hypothesis, uem=reference_collar_uem
    )
    assert 0.0 < expected < 1.0
    score = DiarizationCompleteness(collar=0.4)(reference, hypothesis, uem=uem)
    assert score == pytest.approx(expected)
