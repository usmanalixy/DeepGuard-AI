import pytest
from deepguard.audio_metrics import equal_error_rate


@pytest.mark.parametrize("scores, expected", [
    ([.1, .9, .2, .8], 0.0),
    ([0., 0., 0., 0.], 0.5),
    ([.9, .1, .8, .2], 1.0),
])
def test_equal_error_rate(scores, expected):
    assert equal_error_rate([0, 1, 0, 1], scores) == expected


def test_equal_error_rate_requires_two_classes():
    with pytest.raises(ValueError):
        equal_error_rate([0, 0], [.1, .2])
