import pytest

pytest.importorskip("meeteval")

from meeteval.io.seglst import SegLST

from pyannote.metrics.transcription import (
    ConcatenatedMinimumPermutationWordErrorRate,
    TimeConstrainedMinimumPermutationWordErrorRate,
    TimeConstrainedOptimalReferenceCombinationWordErrorRate,
    WordErrorRate,
)

METRICS = [
    WordErrorRate,
    ConcatenatedMinimumPermutationWordErrorRate,
    TimeConstrainedMinimumPermutationWordErrorRate,
    TimeConstrainedOptimalReferenceCombinationWordErrorRate,
]

TRANSCRIPT = SegLST(
    [
        {
            "session_id": "test",
            "speaker": "A",
            "start_time": 0.0,
            "end_time": 1.0,
            "words": "hello world",
        }
    ]
)


@pytest.mark.parametrize("metric_class", METRICS)
def test_empty_hypothesis_counts_every_reference_word_as_deleted(metric_class):
    metric = metric_class()
    assert metric(TRANSCRIPT, SegLST([])) == pytest.approx(1.0)
    components = metric(TRANSCRIPT, SegLST([]), detailed=True)
    assert components["total"] == 2
    assert components["deletion"] == 2
    assert components["insertion"] == 0
    assert components["substitution"] == 0


@pytest.mark.parametrize("metric_class", METRICS)
def test_empty_reference_counts_every_hypothesis_word_as_inserted(metric_class):
    components = metric_class()(SegLST([]), TRANSCRIPT, detailed=True)
    assert components["total"] == 0
    assert components["insertion"] == 2
    assert components["deletion"] == 0


@pytest.mark.parametrize("metric_class", METRICS)
def test_empty_reference_and_hypothesis(metric_class):
    assert metric_class()(SegLST([]), SegLST([])) == 0.0


@pytest.mark.parametrize("metric_class", METRICS)
def test_an_empty_file_does_not_stop_accumulation(metric_class):
    metric = metric_class()
    metric(TRANSCRIPT, TRANSCRIPT)
    metric(TRANSCRIPT, SegLST([]))
    assert abs(metric) == pytest.approx(0.5)


@pytest.mark.parametrize("metric_class", METRICS)
def test_different_sessions_still_raise(metric_class):
    other = SegLST([dict(segment, session_id="other") for segment in TRANSCRIPT])
    with pytest.raises(ValueError):
        metric_class()(TRANSCRIPT, other)
