import numpy as np
import pytest

from supermimic.badminton.video_stance import reshape, stance_path


def test_high_speed_reply_has_bounded_adjustment_and_unchanged_landing():
    t = np.array([1., 2.5, 2.91, 4.])
    goal = np.array([[-3., .1, 1.], [6.6, 1.1, 1.85], [-4.25, 1.54, 1.12], [2., 1.7, 1.]])
    ground = np.array([-1.2, -.2, .013, 4.83])
    old = goal.copy()
    times, step, extra = reshape(t, goal, ground, 25., .84, .70, 34.)
    assert times[0] == t[0] and times[-1] == t[-1]
    assert 0 < t[1]-times[1] <= .70/25+1e-9
    assert 0 < times[2]-t[2] <= .70/25+1e-9
    assert -.84 <= step[1] < -.4 and .4 < step[2] <= .84
    assert abs(extra).max() <= .4
    assert step[0] == step[-1] == 0
    np.testing.assert_equal(goal, old)
    np.testing.assert_equal(ground, [-1.2, -.2, .013, 4.83])


def test_pose_adjustment_is_local_to_one_side_and_never_teleports():
    t = np.array([.32, 1.32, 1.78, 2.24, 2.8])
    sides = np.array([0,1,0,1,0])
    space = np.array([0., -.6, .54, 0., 0.])
    s = np.arange(0., 3.61, .01)
    far = stance_path(s, t, sides, space, 1)
    assert np.all(far <= 1e-9) and np.max(np.abs(np.diff(far))) < .026
    np.testing.assert_allclose(far[[0,132,224,360]], [0.,-.6,0.,0.], atol=1e-9)
    np.testing.assert_allclose(stance_path(s, t, sides, space, 0)[[32,178,280]], [0,.54,0.], atol=1e-9)


def test_ordinary_rally_is_unchanged_and_invalid_bounds_are_rejected():
    t = np.array([1., 2.4, 3.4])
    p = np.array([[-2.,0.,1.], [3.,1.,2.], [-1.,.4,1.]])
    args = (t,p,None,25.)
    y,h,d = reshape(*args, .8, .7, 34.)
    np.testing.assert_equal(y,t)
    np.testing.assert_equal(h,0.)
    np.testing.assert_equal(d,0.)
    for advance,slack,limit in [(-.1, .7, 34.), (.8, 1.3, 34.), (.7,.6,np.nan)]:
        with pytest.raises(ValueError):
            reshape(*args,advance,slack,limit)
