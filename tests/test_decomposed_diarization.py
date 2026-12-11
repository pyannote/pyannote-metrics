import math
import random

import pytest
from pyannote.core import Annotation, Segment, Timeline

from pyannote.metrics.diarization import DecomposedDiarizationErrorRate as DDER
from pyannote.metrics.diarization import DiarizationErrorRate as DER


def annotation(segments):
    result = Annotation(uri="file")
    for start, end, label in segments:
        result[Segment(start, end), result.new_track(Segment(start, end))] = label
    return result


A, S, FILL = [(0, 1, "A"), (1.5, 2.5, "A")], [(0, 1, "s"), (2, 3, "s")], [(0, 2.5, "s")]
SPLIT, UEM = [(0, 3, "A")], Timeline([Segment(0, 4)])


@pytest.mark.parametrize(
    "ref,hyp,threshold,expected",  # missed (pause, core), false alarm (pause, core)
    [
        (A, FILL, 1.0, [0, 0, 0.5, 0]),  # reference pause filled by hypothesis
        (A, FILL, 0.4, [0, 0, 0, 0.5]),  # pause longer than threshold
        (SPLIT, S, math.inf, [1, 0, 0, 0]),  # hypothesis pause filled by reference
        ([(1, 2, "A")], S, math.inf, [0, 1, 0, 2]),  # isolated segment, Fig. 2(b)
        (A, A + [(0.5, 2, "B")], math.inf, [0, 0, 0, 1.5]),  # unmapped speaker
        (SPLIT + [(0, 3, "B")], S + [(0, 1, "t"), (2, 3, "t")], 1, [2, 0, 0, 0]),
    ],
)
def test_decomposition(ref, hyp, threshold, expected):
    metric = DDER(pause_threshold=threshold)
    detail = metric(annotation(ref), annotation(hyp), uem=UEM, detailed=True)
    components = metric.metric_components()[-4:]
    assert [detail[c] for c in components] == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("collar", [0.0, 0.5])
def test_der_parity(seed, collar):
    rng, kwargs = random.Random(seed), {"collar": collar, "skip_overlap": collar > 0}
    segs = [(t / 10, t / 10 + rng.uniform(0.1, 3)) for t in rng.sample(range(190), 30)]
    ref = annotation([(s, e, rng.choice("ABC")) for s, e in segs[:15]])
    hyp = annotation([(s, e, rng.choice("wxyz")) for s, e in segs[15:]])
    uem = Timeline([Segment(0, 12), Segment(13, 20)])
    expected = DER(**kwargs)(ref, hyp, uem=uem, detailed=True)
    detail = DDER(pause_threshold=1.0, **kwargs)(ref, hyp, uem=uem, detailed=True)
    assert {c: detail[c] for c in expected} == pytest.approx(expected)
