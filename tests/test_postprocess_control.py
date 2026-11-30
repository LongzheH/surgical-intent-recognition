import numpy as np

from surgintent.control import ControllerConfig, ForceGuidedFollower, IntentController, MockRobot, plan_bspline_path
from surgintent.models import rule_predict
from surgintent.postprocess import (AbnormalVoter, ReclassifyConfig, State, causal_prob_average,
                                    debounce_sequence, reclassify)


def test_reclassify_states():
    assert reclassify(0, [0.1, 0, 0]) == State.STOP
    assert reclassify(0, [2.0, 0, 0]) == State.ABNORMAL          # STOP predicted but force present
    assert reclassify(2, [1.0, 0, 0]) == State.X_POS_SMALL
    assert reclassify(2, [5.0, 0, 0]) == State.X_POS_LARGE
    assert reclassify(5, [0, 0, -2.0]) == State.DRILL_IN
    assert reclassify(6, [0, 0, 2.0]) == State.DRILL_OUT
    assert reclassify(2, [20.0, 0, 0]) == State.ABNORMAL         # over safety limit


def test_angle_check_rejects_opposite_force():
    assert reclassify(2, [-1.0, 0, 0], ReclassifyConfig(max_angle_deg=75)) == State.ABNORMAL
    assert reclassify(2, [-1.0, 0, 0], ReclassifyConfig(max_angle_deg=360)) == State.X_POS_SMALL


def test_abnormal_voter_holds_last_valid_state():
    v = AbnormalVoter(3)
    assert v(State.X_POS_SMALL) == State.X_POS_SMALL
    assert v(State.ABNORMAL) == State.X_POS_SMALL
    assert v(State.ABNORMAL) == State.X_POS_SMALL
    assert v(State.ABNORMAL) == State.ABNORMAL


def test_debounce_and_prob_average():
    y = np.array([0, 0, 2, 0, 2, 2, 2, 2, 2, 0])
    np.testing.assert_array_equal(debounce_sequence(y, 3), [0, 0, 0, 0, 0, 0, 2, 2, 2, 2])
    p = np.eye(3)[[0, 0, 1, 1]]
    np.testing.assert_allclose(causal_prob_average(p, 2)[-1], [0, 1, 0])


def test_rule_baseline_mapping():
    f = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [0.1, 0, 0]], float)
    np.testing.assert_array_equal(rule_predict(f), [2, 1, 4, 3, 6, 5, 0])


def test_controller_moves_and_fails_safe():
    robot = MockRobot()
    c = IntentController(robot, ControllerConfig(debounce=2))
    for _ in range(3):
        c(State.DRILL_IN)
    assert robot.vel[2] < 0
    for _ in range(2):
        c(State.ABNORMAL)
    assert np.all(robot.vel == 0)


def test_force_guided_follower_advances_only_when_pushing():
    path = plan_bspline_path(np.array([[0, 0, 0], [0.05, 0.01, 0], [0.1, 0, 0]]), n=100)
    fol = ForceGuidedFollower(path)
    for _ in range(20):
        fol([0.2, 0, 0])
    assert fol.idx == 0
    for _ in range(50):
        fol([3.0, 0, 0])
    assert fol.idx > 30
    i = fol.idx
    for _ in range(10):
        fol([5.0, 0, 0], allowed=False)
    assert fol.idx == i
