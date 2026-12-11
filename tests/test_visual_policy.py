import numpy as np
import pytest
from deepguard.visual_policy import choose_policy, mean_logit, report


def test_grid_prefers_fewer_frames_and_default_on_tie():
    vals = np.array([-2., -1., 1., 2.])
    assert mean_logit(np.arange(12), 4) == 5.25
    policy = choose_policy({4: vals, 12: vals}, [0, 0, 1, 1])
    assert policy["frame_count"] == 4 and policy["logit_boundary"] == 0
    assert report({4: vals}, np.array([0, 0, 1, 1]), 1., policy)["selected_decisions"]["accuracy"] == 1.


def test_validation_can_reduce_false_negatives_with_negative_boundary():
    policy = choose_policy({4: [-2., -1.5, -.25, .7]}, [0, 0, 1, 1])
    assert policy["logit_boundary"] == -.5


def test_one_class_validation_rejected():
    with pytest.raises(ValueError, match="both classes"):
        choose_policy({4: [0]}, [0])
