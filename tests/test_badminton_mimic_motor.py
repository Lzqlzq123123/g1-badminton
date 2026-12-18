import numpy as np
import torch


def test_motor_input_matches_native_GenCoord_states_for_rotated_base():
    from supermimic.badminton.mimic_motor import state
    from supermimic.utils.gencoord_helpers import compute_gencoord_state
    from mjlab.utils.lab_api.math import matrix_from_quat
    q=torch.randn(7,36)
    q[:,3:7]=torch.nn.functional.normalize(q[:,3:7],dim=-1)
    v=torch.randn(7,35)
    mat=matrix_from_quat(q[:,3:7])
    omega=(mat@v[:,3:6,None]).squeeze(-1)
    full=torch.cat([q,v[:,:3],omega,v[:,6:]],1)
    torch.testing.assert_close(state(q,v),compute_gencoord_state(full),rtol=1e-5,atol=1e-5)


def test_running_requires_load_free_phase_and_running_speed():
    from supermimic.badminton.mimic_motor import events
    z=np.array([[.01,0.],[.03,.04],[.05,.08],[.03,0.],[.02,.03],[0,0]])
    loads=np.array([[0,240],[0,0],[0,0],[0,290],[0,120],[150,150]])
    movement=events(z,loads,np.array([0,2.,2.2,2.5,2.,.8]))
    assert movement["flight_frames"]==2 and movement["longest_flight_s"]==.04
    assert movement["running_flight_frames"]==2
    assert events(z,loads,np.zeros(6))["running_flight_frames"]==0


def test_g1_racket_actuators_respect_joint_order():
    from supermimic.badminton.mimic_motor import build,MotorMap
    m,d,mot=build('left')
    assert len(mot.a)==29 and len(set(mot.a))==29
    assert np.array_equal(m.actuator_trnid[mot.a,0],m.dof_jntid[mot.dq])
    assert mot.foot_capsules.shape==(2,7)
    assert not hasattr(mot,'policies')
