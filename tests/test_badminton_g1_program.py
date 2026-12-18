import numpy as np
import pytest


def teacher():
    steps=np.array([20,19,20,21])
    return dict(steps=steps,t=np.r_[0,np.cumsum(steps)]*.0005,
        q=np.tile(np.r_[0.,0.,.74,1.,np.zeros(32)],(5,1)),v=np.zeros((5,35)),
        hits=np.zeros((5,8)),recoil=np.zeros((4,35)),
        ctrl=np.full((4,29),777.),K=np.full((4,29,70),321.),warm=np.full((5,35),4.))


def test_runtime_reference_cannot_read_motor_commands_or_teacher_feedback():
    from supermimic.badminton.g1_program import reference,execute
    plan=teacher()
    ref=reference(plan)
    assert set(ref)=={'q','v','t','steps','hits','recoil'}
    assert all(not np.shares_memory(ref[k],plan[k]) for k in ref)
    class Policy:
        def infer(self,q,v):
            return q[:-1,7:]+.09,np.zeros((len(v)-1,29,70))
    result=execute(ref,Policy())
    np.testing.assert_array_equal(result['K'],0.)
    np.testing.assert_allclose(result['ctrl'],.09)
    assert 'K' not in ref
    with pytest.raises(ValueError):
        execute(dict(ref,ctrl=plan['ctrl']),Policy())


def test_reference_rejects_control_time_mismatch_and_invalid_servo_predictions():
    from supermimic.badminton.g1_program import reference,execute
    plan=teacher()
    ref=reference(plan)
    plan['steps'][1]=22
    with pytest.raises(ValueError,match='clock'):
        reference(plan)
    class Policy:
        def infer(self,q,v):
            return np.full((len(q)-1,29),np.nan),np.zeros((len(q)-1,29,70))
    with pytest.raises(ValueError,match='motor'):
        execute(ref,Policy())
