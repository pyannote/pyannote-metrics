import pytest
from pyannote.core import Annotation, Segment, Timeline

from pyannote.metrics.segmentation import (
    SegmentationCoverage,
    SegmentationPurity,
    SegmentationPurityCoverageFMeasure,
)

METRICS = [
    SegmentationCoverage,
    SegmentationPurity,
    SegmentationPurityCoverageFMeasure,
]


@pytest.fixture
def reference():
    reference = Annotation()
    reference[Segment(0, 20)] = "A"
    reference[Segment(20, 40)] = "B"
    return reference


@pytest.fixture
def hypothesis():
    hypothesis = Annotation()
    hypothesis[Segment(0, 5)] = "a"
    hypothesis[Segment(5, 25)] = "b"
    hypothesis[Segment(25, 40)] = "c"
    return hypothesis


@pytest.mark.parametrize("metric_class", METRICS)
def test_empty_annotations(metric_class):
    """Empty annotations produce an empty cooccurrence matrix, which used to
    raise ValueError from np.max (and ZeroDivisionError once reached)."""
    metric = metric_class()
    assert metric(Annotation(), Annotation()) == 1.0


@pytest.mark.parametrize("metric_class", METRICS)
def test_empty_hypothesis(metric_class, reference):
    metric = metric_class()
    assert metric(reference, Annotation()) == 1.0


@pytest.mark.parametrize("metric_class", METRICS)
def test_empty_reference(metric_class, hypothesis):
    metric = metric_class()
    assert metric(Annotation(), hypothesis) == 1.0


def test_perfect_segmentation(reference):
    for metric_class in METRICS:
        assert metric_class()(reference, reference) == 1.0


def test_imperfect_segmentation(reference, hypothesis):
    """Guarding the empty case must not change the values for real input."""
    assert SegmentationPurity()(reference, hypothesis) == pytest.approx(0.875)
    assert SegmentationCoverage()(reference, hypothesis) == pytest.approx(0.75)
    assert SegmentationPurityCoverageFMeasure()(reference, hypothesis) == pytest.approx(
        0.8076923076923077
    )


@pytest.mark.parametrize(
    "metric_class, expected",
    [
        (SegmentationCoverage, 10 / 15),
        (SegmentationPurity, 13 / 15),
        (SegmentationPurityCoverageFMeasure, 52 / 69),
    ],
)
def test_disjoint_uem(metric_class, expected, reference, hypothesis):
    uem = Timeline([Segment(0, 10), Segment(18, 23)])
    assert metric_class()(reference, hypothesis, uem=uem) == pytest.approx(expected)


def test_uem_gap_shorter_than_tolerance(reference):
    uem = Timeline([Segment(0, 3.9), Segment(4.1, 12)])
    hypothesis = Timeline([Segment(0, 4), Segment(4, 12)])
    detail = SegmentationCoverage()(reference, hypothesis, uem=uem, detailed=True)
    assert detail["total duration"] == pytest.approx(11.8)
    assert detail["segmentation coverage"] == 1.0


@pytest.mark.parametrize("inside", [Segment(0, 2), Segment(8, 10)])
def test_uem_keeps_uncovered_reference(inside):
    reference = Annotation()
    reference[Segment(0, 10)] = "A"
    reference[Segment(12, 20)] = "B"
    uem = Timeline([Segment(0, 10)])
    for hypothesis in (Timeline([inside]), Timeline([inside, Segment(12, 20)])):
        detail = SegmentationCoverage()(reference, hypothesis, uem=uem, detailed=True)
        assert detail["total duration"] == 10
        assert detail["segmentation coverage"] == pytest.approx(0.8)
        metric = SegmentationPurityCoverageFMeasure()
        metric(reference, hypothesis, uem=uem)
        assert metric.compute_metrics() == pytest.approx((1.0, 0.8, 8 / 9))


def test_uem_without_hypothesis_boundaries(reference):
    uem = Timeline([Segment(10, 30)])
    hypothesis = Timeline([Segment(35, 40)])
    detail = SegmentationPurity()(reference, hypothesis, uem=uem, detailed=True)
    assert detail["total duration"] == 20
    assert detail["segmentation purity"] == 0.5


def test_segment_uem(reference, hypothesis):
    assert SegmentationCoverage()(reference, hypothesis, uem=Segment(0, 10)) == 0.5


def test_uncovered_reference_without_uem(reference):
    hypothesis = Timeline([Segment(0, 2)])
    detail = SegmentationCoverage()(reference, hypothesis, detailed=True)
    assert detail["total duration"] == 2
    assert detail["segmentation coverage"] == 1.0
